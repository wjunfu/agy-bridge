package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
)

const (
	acpMaxReplyBytes = 128 * 1024
	acpMaxUses       = 12
)

// findAgy locates the Google Antigravity CLI binary (`agy` / `agy.exe`).
func findAgy() string {
	for _, env := range []string{"AGY_BRIDGE_BIN", "OPENDIVE_AGY_BIN", "FREEFALL_AGY_BIN"} {
		if p := strings.TrimSpace(os.Getenv(env)); p != "" {
			if st, err := os.Stat(p); err == nil && !st.IsDir() {
				return p
			}
		}
	}
	names := []string{"agy"}
	if runtime.GOOS == "windows" {
		names = []string{"agy.exe", "agy"}
	}
	for _, n := range names {
		if p, err := exec.LookPath(n); err == nil {
			return p
		}
	}
	var candidates []string
	if runtime.GOOS == "windows" {
		if local := os.Getenv("LOCALAPPDATA"); local != "" {
			candidates = append(candidates,
				filepath.Join(local, "agy", "bin", "agy.exe"),
				filepath.Join(local, "Programs", "Antigravity", "agy.exe"),
			)
		}
		if home, err := os.UserHomeDir(); err == nil {
			candidates = append(candidates,
				filepath.Join(home, ".local", "bin", "agy.exe"),
				filepath.Join(home, "AppData", "Local", "agy", "bin", "agy.exe"),
			)
		}
	} else if home, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates, filepath.Join(home, ".local", "bin", "agy"))
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

// acpWorker keeps a warm `agy acp` subprocess and creates a fresh ACP session
// per OpenAI chat completion request, streaming agent_message_chunk live.
type acpWorker struct {
	exe  string
	args []string // nil -> default ["acp", "--sandbox", "--include-default-customizations=false"]

	mu          sync.Mutex
	cmd         *exec.Cmd
	stdin       io.WriteCloser
	stdout      *bufio.Reader
	workDir     string
	seq         int
	initialized bool
	uses        int
}

func newACPWorker(exe string, args []string) *acpWorker {
	return &acpWorker{exe: exe, args: args}
}

func (w *acpWorker) Close() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.closeLocked()
}

func (w *acpWorker) closeLocked() {
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	if w.cmd != nil {
		if w.cmd.Process != nil {
			_ = w.cmd.Process.Kill()
		}
		_ = w.cmd.Wait()
		w.cmd = nil
	}
	w.stdout = nil
	w.initialized = false
	w.uses = 0
	w.seq = 0
	if w.workDir != "" {
		_ = os.RemoveAll(w.workDir)
		w.workDir = ""
	}
}

func (w *acpWorker) ensureProcLocked() error {
	if w.cmd != nil && w.uses < acpMaxUses {
		return nil
	}
	w.closeLocked()
	dir, err := os.MkdirTemp("", "agy-bridge-*")
	if err != nil {
		return err
	}
	args := w.args
	if args == nil {
		args = []string{"acp", "--sandbox", "--include-default-customizations=false"}
	}
	cmd := exec.Command(w.exe, args...)
	cmd.Dir = dir
	hideWindow(cmd)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		_ = os.RemoveAll(dir)
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		_ = os.RemoveAll(dir)
		return err
	}
	cmd.Stderr = io.Discard
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = os.RemoveAll(dir)
		return fmt.Errorf("failed to start agy acp: %w", err)
	}
	w.cmd = cmd
	w.stdin = stdin
	w.stdout = bufio.NewReaderSize(stdout, 1024*1024)
	w.workDir = dir
	w.initialized = false
	w.uses = 0
	w.seq = 0
	return nil
}

func (w *acpWorker) writeJSONLocked(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	_, err = w.stdin.Write(b)
	return err
}

func (w *acpWorker) callLocked(ctx context.Context, method string, params map[string]any, sessionID string, onChunk func(string)) (map[string]any, error) {
	w.seq++
	id := w.seq
	if err := w.writeJSONLocked(map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"method":  method,
		"params":  params,
	}); err != nil {
		return nil, fmt.Errorf("agy write %s: %w", method, err)
	}

	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-ctx.Done():
			if w.cmd != nil && w.cmd.Process != nil {
				_ = w.cmd.Process.Kill()
			}
		case <-done:
		}
	}()

	totalBytes := 0
	for {
		rawLine, err := w.stdout.ReadString('\n')
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, fmt.Errorf("agy CLI exited during %s: %w", method, err)
		}
		rawLine = strings.TrimSpace(rawLine)
		if rawLine == "" {
			continue
		}
		var pkt map[string]any
		if err := json.Unmarshal([]byte(rawLine), &pkt); err != nil {
			continue
		}
		evMethod, _ := pkt["method"].(string)
		if evMethod != "" {
			if reqID, hasID := pkt["id"]; hasID {
				if evMethod == "session/request_permission" {
					_ = w.writeJSONLocked(map[string]any{
						"jsonrpc": "2.0",
						"id":      reqID,
						"result":  map[string]any{"outcome": map[string]any{"outcome": "cancelled"}},
					})
				} else {
					_ = w.writeJSONLocked(map[string]any{
						"jsonrpc": "2.0",
						"id":      reqID,
						"error":   map[string]any{"code": -32601, "message": "Unsupported"},
					})
				}
				continue
			}
			if evMethod == "session/update" && method == "session/prompt" && onChunk != nil {
				p, _ := pkt["params"].(map[string]any)
				if p == nil || p["sessionId"] != sessionID {
					continue
				}
				upd, _ := p["update"].(map[string]any)
				if upd == nil {
					continue
				}
				if kind, _ := upd["sessionUpdate"].(string); kind == "agent_message_chunk" {
					content, _ := upd["content"].(map[string]any)
					if content != nil && content["type"] == "text" {
						if txt, ok := content["text"].(string); ok && txt != "" {
							totalBytes += len(txt)
							if totalBytes > acpMaxReplyBytes {
								return nil, errors.New("agy reply exceeded maximum length")
							}
							onChunk(txt)
						}
					}
				}
			}
			continue
		}

		respID, ok := pkt["id"].(float64)
		if !ok || int(respID) != id {
			continue
		}
		if errObj, hasErr := pkt["error"]; hasErr && errObj != nil {
			return nil, fmt.Errorf("agy %s error: %v", method, errObj)
		}
		res, _ := pkt["result"].(map[string]any)
		if res == nil {
			res = map[string]any{}
		}
		return res, nil
	}
}

func (w *acpWorker) Prompt(ctx context.Context, modelID string, blocks []map[string]any, onChunk func(string)) (string, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if err := w.ensureProcLocked(); err != nil {
		return "", err
	}
	if !w.initialized {
		initRes, err := w.callLocked(ctx, "initialize", map[string]any{
			"protocolVersion":    1,
			"clientCapabilities": map[string]any{},
		}, "", nil)
		if err != nil {
			w.closeLocked()
			return "", err
		}
		if caps, ok := initRes["agentCapabilities"].(map[string]any); ok {
			if pc, ok := caps["promptCapabilities"].(map[string]any); ok {
				if imgOK, ok := pc["image"].(bool); ok && !imgOK {
					w.closeLocked()
					return "", errors.New("installed agy CLI does not support ACP images; please update agy")
				}
			}
		}
		w.initialized = true
	}

	turnDir, err := os.MkdirTemp(w.workDir, "turn-*")
	if err != nil {
		w.closeLocked()
		return "", err
	}
	defer os.RemoveAll(turnDir)

	sessRes, err := w.callLocked(ctx, "session/new", map[string]any{
		"cwd":        turnDir,
		"mcpServers": []any{},
	}, "", nil)
	if err != nil {
		w.closeLocked()
		return "", err
	}
	sessionID, _ := sessRes["sessionId"].(string)
	if sessionID == "" {
		w.closeLocked()
		return "", errors.New("agy session/new returned empty sessionId")
	}
	if modes, ok := sessRes["modes"].(map[string]any); ok {
		if cur, _ := modes["currentModeId"].(string); cur != "" && cur != "default" {
			if _, err := w.callLocked(ctx, "session/set_mode", map[string]any{
				"sessionId": sessionID,
				"modeId":    "default",
			}, sessionID, nil); err != nil {
				w.closeLocked()
				return "", err
			}
		}
	}
	if modelID != "" && modelID != "default" {
		if _, err := w.callLocked(ctx, "session/set_model", map[string]any{
			"sessionId": sessionID,
			"modelId":   modelID,
		}, sessionID, nil); err != nil {
			w.closeLocked()
			return "", err
		}
	}

	var full strings.Builder
	_, err = w.callLocked(ctx, "session/prompt", map[string]any{
		"sessionId": sessionID,
		"prompt":    blocks,
	}, sessionID, func(chunk string) {
		full.WriteString(chunk)
		if onChunk != nil {
			onChunk(chunk)
		}
	})
	if err != nil {
		w.closeLocked()
		return full.String(), err
	}
	w.uses++
	return full.String(), nil
}

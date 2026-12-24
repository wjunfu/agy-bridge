package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

type chatRequest struct {
	Model    string        `json:"model"`
	Messages []chatMessage `json:"messages"`
	Stream   bool          `json:"stream"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url"`
}

func normalizeModel(model string) string {
	m := strings.TrimSpace(model)
	low := strings.ToLower(m)
	for _, prefix := range []string{"agy/", "antigravity/"} {
		if strings.HasPrefix(low, prefix) {
			m = strings.TrimSpace(m[len(prefix):])
			low = strings.ToLower(m)
			break
		}
	}
	if low == "" || low == "default" || low == "agy" || low == "antigravity" {
		return "default"
	}
	return m
}

func parseDataURL(u string) (mimeType, b64 string, ok bool) {
	if !strings.HasPrefix(u, "data:") {
		return "", "", false
	}
	rest := u[len("data:"):]
	meta, data, found := strings.Cut(rest, ",")
	if !found || !strings.Contains(strings.ToLower(meta), ";base64") {
		return "", "", false
	}
	mimeType, _, _ = strings.Cut(meta, ";")
	mimeType = strings.TrimSpace(mimeType)
	if mimeType == "" {
		mimeType = "image/jpeg"
	}
	data = strings.TrimSpace(data)
	if data == "" {
		return "", "", false
	}
	return mimeType, data, true
}

func buildPromptBlocks(messages []chatMessage) []map[string]any {
	var textParts []string
	textParts = append(textParts,
		"Act strictly as a direct chat/vision completion model. Do not call any external tools, read local files, or request permissions. Follow the user/system prompt format exactly.",
	)
	type imgBlock struct {
		mime string
		data string
	}
	var images []imgBlock

	for _, msg := range messages {
		role := strings.TrimSpace(msg.Role)
		if role == "" {
			role = "user"
		}
		var asString string
		if err := json.Unmarshal(msg.Content, &asString); err == nil {
			if strings.TrimSpace(asString) != "" {
				textParts = append(textParts, fmt.Sprintf("[%s]\n%s", role, asString))
			}
			continue
		}
		var parts []contentPart
		if err := json.Unmarshal(msg.Content, &parts); err == nil {
			var msgTexts []string
			for _, p := range parts {
				switch p.Type {
				case "text", "input_text":
					if strings.TrimSpace(p.Text) != "" {
						msgTexts = append(msgTexts, p.Text)
					}
				case "image_url", "input_image":
					if p.ImageURL != nil {
						if mime, b64, ok := parseDataURL(p.ImageURL.URL); ok {
							images = append(images, imgBlock{mime: mime, data: b64})
						}
					}
				}
			}
			if len(msgTexts) > 0 {
				textParts = append(textParts, fmt.Sprintf("[%s]\n%s", role, strings.Join(msgTexts, "\n")))
			}
		}
	}

	if len(images) > 4 {
		images = images[len(images)-4:]
	}
	blocks := make([]map[string]any, 0, 1+len(images))
	blocks = append(blocks, map[string]any{
		"type": "text",
		"text": strings.Join(textParts, "\n\n"),
	})
	for _, img := range images {
		blocks = append(blocks, map[string]any{
			"type":     "image",
			"mimeType": img.mime,
			"data":     img.data,
		})
	}
	return blocks
}

func listAgyModels(exe string) []string {
	models := []string{"agy/default"}
	if exe == "" {
		return models
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "models")
	hideWindow(cmd)
	out, err := cmd.Output()
	if err != nil {
		return models
	}
	seen := map[string]bool{"agy/default": true}
	for _, ln := range strings.Split(string(out), "\n") {
		f := strings.Fields(strings.TrimSpace(ln))
		if len(f) == 0 {
			continue
		}
		cand := f[0]
		if strings.HasPrefix(cand, "-") || strings.EqualFold(cand, "id") || strings.EqualFold(cand, "model") || strings.EqualFold(cand, "available") {
			continue
		}
		id := "agy/" + cand
		if !seen[id] {
			seen[id] = true
			models = append(models, id)
		}
	}
	return models
}

func newHandler(worker *acpWorker, listModels func() []string) http.Handler {
	mux := http.NewServeMux()

	writeCORS := func(w http.ResponseWriter) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	}

	writeError := func(w http.ResponseWriter, code int, msg string) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": msg,
				"type":    "agy_bridge_error",
			},
		})
	}

	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		writeCORS(w)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "backend": "agy-acp"})
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeCORS(w)
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		ids := listModels()
		data := make([]map[string]any, 0, len(ids))
		now := time.Now().Unix()
		for _, id := range ids {
			data = append(data, map[string]any{
				"id":       id,
				"object":   "model",
				"created":  now,
				"owned_by": "antigravity",
			})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
	})

	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		writeCORS(w)
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required")
			return
		}
		var req chatRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 32<<20)).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON request: "+err.Error())
			return
		}
		if len(req.Messages) == 0 {
			writeError(w, http.StatusBadRequest, "messages must not be empty")
			return
		}
		modelID := normalizeModel(req.Model)
		displayModel := req.Model
		if strings.TrimSpace(displayModel) == "" {
			displayModel = "agy/default"
		}
		blocks := buildPromptBlocks(req.Messages)
		created := time.Now().Unix()
		compID := fmt.Sprintf("chatcmpl-agy-%d", time.Now().UnixNano())

		ctx, cancel := context.WithTimeout(r.Context(), 90*time.Second)
		defer cancel()

		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Connection", "keep-alive")
			flusher, _ := w.(http.Flusher)

			sendChunk := func(delta map[string]any, finish any) {
				payload := map[string]any{
					"id":      compID,
					"object":  "chat.completion.chunk",
					"created": created,
					"model":   displayModel,
					"choices": []map[string]any{{
						"index":         0,
						"delta":         delta,
						"finish_reason": finish,
					}},
				}
				b, _ := json.Marshal(payload)
				_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
				if flusher != nil {
					flusher.Flush()
				}
			}

			sentRole := false
			_, err := worker.Prompt(ctx, modelID, blocks, func(chunk string) {
				if !sentRole {
					sendChunk(map[string]any{"role": "assistant", "content": chunk}, nil)
					sentRole = true
					return
				}
				sendChunk(map[string]any{"content": chunk}, nil)
			})
			if err != nil {
				log.Printf("agy-bridge stream error: %v", err)
				if !sentRole {
					sendChunk(map[string]any{"role": "assistant", "content": ""}, "stop")
				}
			} else {
				if !sentRole {
					sendChunk(map[string]any{"role": "assistant", "content": ""}, nil)
				}
				sendChunk(map[string]any{}, "stop")
			}
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			return
		}

		reply, err := worker.Prompt(ctx, modelID, blocks, nil)
		if err != nil {
			log.Printf("agy-bridge error: %v", err)
			writeError(w, http.StatusBadGateway, err.Error())
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      compID,
			"object":  "chat.completion",
			"created": created,
			"model":   displayModel,
			"choices": []map[string]any{{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": reply,
				},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{
				"prompt_tokens":     0,
				"completion_tokens": 0,
				"total_tokens":      0,
			},
		})
	})

	return mux
}

func main() {
	addr := flag.String("addr", "127.0.0.1:8787", "local listen address (loopback recommended)")
	flag.Parse()

	exe := findAgy()
	if exe == "" {
		log.Fatal("Antigravity CLI (agy / agy.exe) not found. Install Antigravity CLI or set AGY_BRIDGE_BIN.")
	}
	worker := newACPWorker(exe, nil)
	defer worker.Close()

	srv := &http.Server{
		Addr:              *addr,
		Handler:           newHandler(worker, func() []string { return listAgyModels(exe) }),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
		<-sig
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		worker.Close()
	}()

	fmt.Println("====================================================")
	fmt.Println("  agy-bridge is running (Antigravity CLI -> OpenAI)")
	fmt.Printf("  agy binary : %s\n", exe)
	fmt.Printf("  Base URL   : http://%s/v1\n", *addr)
	fmt.Println("  Model ID   : agy/default")
	fmt.Println("  API Key    : local (any non-empty string works)")
	fmt.Println("====================================================")
	fmt.Println("Press Ctrl+C to stop.")

	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}

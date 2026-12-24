package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

// TestHelperMockAgy acts as a mock `agy acp` subprocess when AGY_BRIDGE_MOCK=1.
func TestHelperMockAgy(t *testing.T) {
	if os.Getenv("AGY_BRIDGE_MOCK") != "1" {
		return
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	write := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Println(string(b))
	}
	for sc.Scan() {
		var pkt map[string]any
		if err := json.Unmarshal(sc.Bytes(), &pkt); err != nil {
			continue
		}
		method, _ := pkt["method"].(string)
		id := pkt["id"]
		switch method {
		case "initialize":
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      id,
				"result": map[string]any{
					"agentCapabilities": map[string]any{
						"promptCapabilities": map[string]any{"image": true},
					},
				},
			})
		case "session/new":
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      id,
				"result": map[string]any{
					"sessionId": "mock-sess",
					"modes":     map[string]any{"currentModeId": "default"},
				},
			})
		case "session/set_model":
			write(map[string]any{"jsonrpc": "2.0", "id": id, "result": map[string]any{}})
		case "session/prompt":
			params, _ := pkt["params"].(map[string]any)
			blocks, _ := params["prompt"].([]any)
			imgCount := 0
			for _, b := range blocks {
				if m, ok := b.(map[string]any); ok && m["type"] == "image" {
					imgCount++
				}
			}
			write(map[string]any{
				"jsonrpc": "2.0",
				"method":  "session/update",
				"params": map[string]any{
					"sessionId": "mock-sess",
					"update": map[string]any{
						"sessionUpdate": "agent_message_chunk",
						"content":       map[string]any{"type": "text", "text": fmt.Sprintf("click 100,200 (images=%d)\n", imgCount)},
					},
				},
			})
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      id,
				"result":  map[string]any{"stopReason": "end_turn"},
			})
		}
	}
	os.Exit(0)
}

func TestChatCompletionsNonStreamAndVision(t *testing.T) {
	t.Setenv("AGY_BRIDGE_MOCK", "1")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	worker := newACPWorker(exe, []string{"-test.run=TestHelperMockAgy"})
	defer worker.Close()

	ts := httptest.NewServer(newHandler(worker, func() []string { return []string{"agy/default"} }))
	defer ts.Close()

	// Check /v1/models
	resp, err := http.Get(ts.URL + "/v1/models")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/v1/models failed: %v %v", resp, err)
	}
	resp.Body.Close()

	// Non-streaming multimodal request (like Wingmode with screenshot).
	body := map[string]any{
		"model":  "agy/default",
		"stream": false,
		"messages": []map[string]any{
			{"role": "system", "content": "Reply with commands."},
			{
				"role": "user",
				"content": []map[string]any{
					{"type": "text", "text": "Click the button"},
					{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,/9j/4AAQSkZJRg=="}},
				},
			},
		},
	}
	raw, _ := json.Marshal(body)
	r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != 200 {
		t.Fatalf("status = %d, want 200", r.StatusCode)
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 || !strings.Contains(out.Choices[0].Message.Content, "images=1") {
		t.Fatalf("unexpected reply: %+v", out)
	}
}

func TestChatCompletionsStreamingSSE(t *testing.T) {
	t.Setenv("AGY_BRIDGE_MOCK", "1")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	worker := newACPWorker(exe, []string{"-test.run=TestHelperMockAgy"})
	defer worker.Close()

	ts := httptest.NewServer(newHandler(worker, func() []string { return []string{"agy/default"} }))
	defer ts.Close()

	body := `{"model":"agy/default","stream":true,"messages":[{"role":"user","content":"hello"}]}`
	r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != 200 {
		t.Fatalf("status = %d, want 200", r.StatusCode)
	}
	var collected strings.Builder
	sc := bufio.NewScanner(r.Body)
	sawDone := false
	for sc.Scan() {
		ln := sc.Text()
		if ln == "data: [DONE]" {
			sawDone = true
			continue
		}
		if strings.HasPrefix(ln, "data: ") {
			var chunk struct {
				Choices []struct {
					Delta struct {
						Content string `json:"content"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if json.Unmarshal([]byte(ln[len("data: "):]), &chunk) == nil && len(chunk.Choices) > 0 {
				collected.WriteString(chunk.Choices[0].Delta.Content)
			}
		}
	}
	if !sawDone {
		t.Fatal("expected SSE stream to end with data: [DONE]")
	}
	if !strings.Contains(collected.String(), "click 100,200") {
		t.Fatalf("unexpected streamed text: %q", collected.String())
	}
}

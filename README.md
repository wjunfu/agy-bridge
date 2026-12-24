# agy-bridge

Lightweight local OpenAI-compatible HTTP bridge (`http://127.0.0.1:8787/v1`) backed by Google Antigravity CLI (`agy acp`), supporting **text, screenshots/images, and SSE streaming** with zero external dependencies.

Works out of the box with **Wingmode (`Local` provider)** and any other OpenAI-compatible client.

## Quick Start (Windows)

1. Make sure Antigravity CLI (`agy`) is installed and signed in on your computer.
2. Double-click **`启动反重力桥接(给Wingmode用).bat`** (keep the window open while using Wingmode).
3. In **Wingmode → Settings → Model → Local**:
   - **Base URL**: `http://127.0.0.1:8787/v1`
   - **Model**: `agy/default`
   - **API Key**: `local` (or leave blank if optional)
4. Switch Wingmode from **Preview** to **Live**, press `Ctrl+Space`, and go!

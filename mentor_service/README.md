# Retired Qwen Mentor Service

This deployment is retired. The separate Qwen-based `ori-mentor` Render service
has been suspended. Do not redeploy this directory.

Ori Small B is now the internal training mentor for Ori Small A. Small A calls
B through its existing authenticated HTTPS `/v1/chat` endpoint for bounded,
advisory reviews during training. B cannot edit data, weights, or promotion
decisions. See `docs/architecture/intelligence.md` for the active design.

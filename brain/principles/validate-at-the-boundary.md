# Validate at the boundary

Check data once, where it enters. Code inside may then rely on it.

- `rust/src/net.rs` refuses non-finite or huge weights when a net loads. The search
  relies on that for an unchecked conversion, too hot a spot for a check of its own.
- `UI/server.py` checks the move time in the request, not in the engine client.
- If hot code relies on such a check, say so in a comment at both ends. Removing the
  check would otherwise look harmless.

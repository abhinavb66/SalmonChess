# Driving engines as processes

For anything that starts engines: the web UI, `gauntlet.py`, tests, new match runners.

- **Never leave a pipe unread.** An engine that fills its stderr pipe blocks forever.
  Read it or let it go to the terminal, as `UI/uci_client.py` does (#65).
- **Stop the engine if starting it fails.** After a handshake timeout, nobody else has
  a handle to it (#51). With two engines, put the second start inside the `try` that
  quits the first: python-chess's thread keeps a crashed worker alive (#52).
- **`queue.Empty` doesn't mean the work is done.** `get_nowait()` on a multiprocessing
  queue also raises it while another worker is reading. One worker then quit, and the
  other played the whole CI job alone. Block on `get()` and send an end marker (#52).
- **Don't give a test a tight time limit.** 0.2 s on a complicated position was often
  too short for the Python Salmon's first depth on a busy machine, and the test failed
  12 of 24 runs under load. Use a fixed depth or a simple position (#65).

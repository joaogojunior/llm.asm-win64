# shared/tlog - the token log

`tlog.asm` keeps one ring of u32 token ids per chat session. Every prompt token that is prefilled and
every token generated is appended, so the ring is the conversation's history while the KV cache holds
only the context. The rings are carved from one heap block; a full ring stops recording (the rest is
counted as dropped) or, with wrap on, overwrites its oldest tokens.

```
tlog_setup(kib, rings)   carve the rings (0 KiB = off); no memory leaves the log off
tlog_put(ring, toks, n, wrap, headroom)   append; returns the notices raised (full / overwriting / nearly full)
tlog_clear(ring)         empty one ring (counts and notices restart); returns what it held
tlog_print_stat(ring, wrap)   how many held, recorded, dropped
tlog_print_dump(ring)    the kept tokens, oldest first, one comma separated line
```

The module owns the rings only. Options (`tlog=KiB`, `tlog_wrap`), the commands and the notices belong
to the kernel: for 02 that is `02-baremetal-os/tlog/`, built with `make os TLOG=1`.

Features built on the log, such as a search over it or moving it off the machine, need only the
ring: they get a read accessor here and their command file under `02-baremetal-os/tlog/`.

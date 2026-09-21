# Trimmed job logs

The raw logs are ~34 MB of progress bars. Each file here keeps only what is worth
retaining:

1. the arm and task line (`TABLE-C <arm> task=... res=... cap=...` or `SHARD <tag> ...`)
2. the **full model-args dict** the run actually used
3. the END line, or the skip/partial line, or the cancellation
4. the final progress line, which gives the per-problem rate

Cluster paths and the node name are redacted (`<DUMPROOT>`, `<REPO>`, `<PATH>`, `<NODE>`)
so nothing here identifies the authors or the machine.

File naming: `tC_<jobid>_<arraytask>.log` are the PRM arms, `sh_<jobid>_<arraytask>.log`
are the sharded code runs, the rest are scoring passes.

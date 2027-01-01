# Measuring text pauses during image encoding

Run each command on a separate fresh, isolated launch with vision and its feature cache enabled. Use the same model, number of slots and image limits. The client generates its own PNGs and contacts only loopback.

```sh
python3 -B tools/bench_vision_interference.py --port 8199 --residents 0
python3 -B tools/bench_vision_interference.py --port 8199 --residents 4
```

Compare image time to first text in both runs. During mixed traffic, compare the p95 and maximum gaps between nonempty text events across residents. Gaps crossing the image send or first text count in full. These are client delivery times and can include pacing. Compare digests between repetitions with the same resident count. Repeat on fresh launches with the same settings before changing the vision policy.

Try `--images 43` only if the image and context limits permit it. Increase `--tokens` if residents end early. The test rejects warm images, partial overlap, wrong answers and unrelated token generation. A very short image request may not provide the 300 ms minimum measurement window.

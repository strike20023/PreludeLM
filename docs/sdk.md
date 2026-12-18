# 🧰 Native Python API

Set `PRELUDE_MODEL` to the trusted local checkpoint and `PRELUDE_ENDPOINT=http://127.0.0.1:18794` for the native session endpoint. For OpenAI clients use [the HTTP API](api.md) on port 30000.

### Token streams

Pass already tokenized IDs in arrival order. Reserve a nonempty suffix for the transition to decode. In this example the prompt is split locally to illustrate the API.

```python
from preludelm import SamplingParams, Session
from preludelm.qwen4 import tokenizer

tok = tokenizer()
ids = tok.apply_chat_template(
    [{"role": "user", "content": "Explain prefix caching in one sentence."}],
    tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
)
with Session(sampling=SamplingParams(max_new_tokens=64)) as session:
    for i in range(0, len(ids) - 1, 8):
        session.prefill(ids[i:min(i + 8, len(ids) - 1)])
    print(session.generate(ids[-1:]))
```

### Video streams

`LiveStream` accepts ordered base64 JPEG events. Supply a known media timestamp schedule and a monotonic wall-clock deadline. The default result is plain text. Use `Task(parse=...)` to provide your own output parser.

```python
from time import monotonic, sleep
from preludelm import LiveStream, Task
from preludelm.warmup import cards

task = Task(prompt="Describe the object's motion in one sentence.")
with LiveStream.from_pretrained(task=task, policy="1") as stream:
    start = monotonic()
    stream.open([0.0, 0.5, 1.0, 1.5], deadline=start + 2)
    for i, image in enumerate(cards(640, 352, 4)):
        sleep(max(0, start + i / 2 - monotonic()))
        stream.append(i, i / 2, image)
    sleep(max(0, start + 2 - monotonic()))
    future = stream.seal()
    # You can open the next window before waiting on this future.
    text, trace = future.result()
    print(text, trace["first_s"])
```

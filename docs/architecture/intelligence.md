# Ori Intelligence and its training mentor

Ori's TensorFlow models are the primary intelligence. **Ori Small A** is the main
small language model. **Ori Small B** is a separate, larger five-layer model that
serves as Small A's internal training mentor.

## Responsibilities

### Small A
- Generates the normal Small language-model responses.
- Is trained and evaluated on its own checkpoint.
- Can only be replaced by a candidate that passes the existing loss, generation,
  and greeting-quality gates.

### Small B — training mentor
- Receives a dedicated mentor-skill curriculum (63 curated training examples
  in this expanded pass) covering answer review, error identification,
  uncertainty, instruction-following, debugging, and teaching targets.
- Each clean mentor example receives three training exposures per B revision
  by default, while general examples and replay remain in the mix. Held-out
  mentor evaluation prompts are still filtered out before any repetition.
- Is evaluated on a separate 16-case mentor benchmark that Small A does not use.
- Uses up to four continuation epochs per approved training revision, subject
  to B's own general, greeting, and mentor-specific quality gates.
- Can optionally continue on a bounded public-domain English corpus for 1-2
  epochs before Ori-specific training. This is explicitly opt-in; when enabled,
  English windows are also replayed during Ori-specific learning to help preserve
  general language behavior. The same independent quality gates still decide
  whether the candidate is promoted.
- Reviews a small, bounded number of weak Small A candidate answers.
- Compares each answer with the held-out reference and reports a verdict,
  concrete issue, and one suggested teaching target.
- Produces advisory feedback only. A human must approve new examples before
  they enter Small A's training data.

Small B has its own five-layer checkpoint and authenticated HTTPS service.
It does not receive tool schemas, execute tools, edit training files, write
Small A's weights, or decide whether either model is promoted.

## Training and promotion flow

```text
Small B's own checkpoint
        |
        v
Ori-specific + mentor-skill training
        |
        v
B-specific held-out mentor benchmark
        |
        v
B's independent quality gates
        |
        +----> accepted B checkpoint only

Small A candidate
        |
        v
Independent held-out evaluation
        |
        v
Small B advisory review
        |
        v
Human review of proposed teaching targets
        |
        v
Curated Small A training examples
        |
        v
Small A's independent quality gates
```

A's and B's checkpoints are never shared during fine-tuning. B's advice is
never treated as ground truth. If B is offline or produces no usable review,
Small A's evaluation continues without it.

## Retired service

The separate Qwen-based `ori-mentor` service is retired and should remain
suspended. Training reviews now use the existing authenticated Ori Small B
service. No Qwen mentor dependency is required.

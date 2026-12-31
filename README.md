# HeDO: Heuristic Deformable Optimizer

Cloth in your browser, solved by a 4.9 KB rule instead of a neural network.

**Play: https://wangmiaowei.github.io/cloth-simulator/**

![A cloth draped over a ball](preview.jpg)

Drag the cloth, the ball or the background. Pin or release the corners. Change wind, stiffness, weight and friction. The cloth does not pass through itself. One HTML file, about 195 KB, works offline.

## Heuristic learning

HeDO is one small update rule. An AI coding agent wrote it and improved it by trial and score. There is no neural network and no gradient descent on weights. While it solves, the rule learns a small spring model of the cloth. It needs one force evaluation per iteration.

## Use the rule

[`rule.py`](rule.py) is the whole method: 4.9 KB of Python, numpy only. It sees forces and moves, never masses, stiffnesses or positions. [`example.py`](example.py) uses it to solve a hanging square of springs:

```bash
python3 example.py
```

```python
state = rule.init(n)                                               # once, for n points
move = rule.update(g, g_prev, move, pinned, ring, state)           # once per iteration; then x = x + move
```

- `g`, `g_prev`: energy gradient (minus the force) now and one iteration ago, `(n, 3)`
- `move`: the last move, zeros at the start, `(n, 3)`; set it to zero at pinned points
- `pinned`: which points are held, `(n,)` of bool
- `ring(v)`: your function that averages an `(n, k)` array over each point and its neighbours

Keep `state`, `g_prev` and `move` from one time step to the next. The rule alone does not stop cloth from passing through itself. The page adds a contact force to the gradient and shortens every move that would cross another layer.

## Compared with NeDO

NeDO, the Neural Deformable Optimizer, is a learned network for the same task.

Means over 8 test scenes that were made after the rule was finished:

| | HeDO (ours) | [NeDO](https://github.com/zhojyu/nedo) network |
|---|---|---|
| Time per step to 1 % residual | 8.1 ms | 22.8 ms |
| Size, code and weights | 4.9 KB | 466 KB |
| Distance from ground truth, mean ± std | 5.0 ± 8.5 mm | 7.4 ± 9.2 mm |

The rule is faster in 7 of the 8 scenes and closer to ground truth in 6 of them. Distance is measured with 10 iterations per step; ground truth is a fully converged Newton solver. Time was measured in C++ on one CPU thread of an Apple M4 Pro. The scenes are small (416 to 1,927 points) and, unlike the page, have no contact of the cloth with itself. GPU speed was not measured.

Miaowei Wang

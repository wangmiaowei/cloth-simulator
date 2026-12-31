# Cloth Simulator

Cloth in your browser, solved by a 4.9 KB rule instead of a neural network.

**Play: https://wangmiaowei.github.io/cloth-simulator/**

![A cloth draped over a ball](preview.jpg)

Drag the cloth, the ball or the background. Pin or release the corners. Change wind, stiffness, weight and friction. One HTML file, about 107 KB, works offline.

## Heuristic learning

An AI coding agent wrote the rule and improved it by trial and score. There is no neural network and no gradient descent on weights. While it solves, the rule learns a small spring model of the cloth. It needs one force evaluation per iteration.

## Compared with NeDO

Means over 8 test scenes that were made after the rule was finished:

| | Heuristic learning (ours) | [NeDO](https://github.com/zhojyu/nedo) network |
|---|---|---|
| Time per step to 1 % residual | 8.1 ms | 22.8 ms |
| Size, code and weights | 4.9 KB | 466 KB |
| Distance from ground truth, mean ± std | 5.0 ± 8.5 mm | 7.4 ± 9.2 mm |

The rule is faster in 7 of the 8 scenes and closer to ground truth in 6 of them. Distance is measured with 10 iterations per step; ground truth is a fully converged Newton solver. Time was measured in C++ on one CPU thread of an Apple M4 Pro. The scenes are small (416 to 1,927 points) and have no contact of the cloth with itself. GPU speed was not measured.

Miaowei Wang

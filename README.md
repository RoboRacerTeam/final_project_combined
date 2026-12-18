# Final Project: Exploring reinforcement learning controllers for autonomous racing

Penn ESE 6150 final project, Fall 2026, Team 14. Report: [PDF](docs/report.pdf)

## Team

<p align="center">
<b>Isabella Huang</b><br>
<a href="https://github.com/IzzyHuang215">GitHub</a> · ihuangg@engineering.upenn.edu · <a href="https://www.linkedin.com/in/ihuangg">LinkedIn</a> · <a href="https://izzyhuang.com">Website</a>
</p>

<p align="center">
<b>Xuan Luo</b><br>
<a href="https://github.com/XuanLuo-CN">GitHub</a> · xuanluo@engineering.upenn.edu
</p>

<p align="center">
<b>Louis Han</b><br>
<a href="https://github.com/euyseok-han">GitHub</a> · louishan@engineering.upenn.edu
</p>

<p align="center">
<b>Lukas Vacek</b><br>
<a href="https://github.com/lukvacek">GitHub</a> · vacek@engineering.upenn.edu
</p>

## Instructions

This project is divided into three parts:
1. Part 1: Building a hierarchical controller for head-to-head overtaking  uses an RT-DETRv2 camera detector and LiDAR ray projection to localize the opponent
2. Part 2: Fine-tuning an end-to-end Lidar PPO policy by adding an automatic emergency braking filter
3. Part 3: Bridging the sim-to-real gap without retraining by using mapping curves to modify the neural network outputs to drive commands for the car

Each part is organized as a sub-folder, please explore each sub-folder for the instructions and running the code.

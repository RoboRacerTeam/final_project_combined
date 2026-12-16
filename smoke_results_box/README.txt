Smoke results from the build box (6 arms, 8 start positions per cell, 60 s episodes, all maps CLOCKWISE).

v2_default_unseen_cap_6.0 / v2_default_unseen_cap_3.5:
  v2 default condition set = the UNSEEN maps only (Bodek, Monza, track3_loop) x 4 friction levels (nominal 1.0489, 0.5, 0.3, 1.5)
  x (solo + one gap-follow opponent). The training map (Spielberg) is not included in any default or pooled row.
v1_previous/: the v1 smoke run, which also contained the Spielberg friction conditions and a Bodek-CCW run.
v1_recomputed_unseen_maps_only.txt: the v1 smoke run recomputed over the unseen maps only (Bodek CW, Monza CW, track3_loop CW;
  nominal friction only, solo + opponent, Spielberg excluded).

Smoke test only (n = 8 starts per cell); use --seeds 20 or more for conclusions.

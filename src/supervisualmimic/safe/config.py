"""Stage 2 Vision safety settings. Weights are constant across updates."""

vision_link_cbf_enabled = True
vision_cbf_static_topk = 2
vision_cbf_patrol_topk = 2
vision_cbf_static_weight = 0.3
vision_cbf_patrol_weight = 0.3
vision_cbf_margin = 0.05
vision_cbf_alpha = 1.5
vision_cbf_query_range = 4.0
vision_cbf_violation_clip = 3.0

vision_future_patrol_enabled = True
vision_future_patrol_weight = 1.0
vision_future_patrol_steps = (10, 20, 30, 40, 50, 60, 70)
vision_future_patrol_time_weights = (1.0, 1.0, 1.0, 0.9, 0.8, 0.65, 0.5)
vision_future_patrol_robot_radius = 0.30
vision_future_patrol_margin = 0.20
vision_future_patrol_distance_scale = 0.60

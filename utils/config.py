from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
image_path = str(PROJECT_ROOT / "assets" / "plan_black_white.jpg")
block_size = 25
drawing_size = 8
acceptance_threshold = 0.40

navigation_block_size = 4
drone_pacing_radius = 6
drone_pacing_min_followers = 2
drone_startup_wait_ticks = 15
drone_startup_catchup_ticks = 10
drone_lookahead_clusters = 2
drone_wall_clearance = 3
drone_wall_cost = 2.0
drone_max_pacing_wait = 30
drone_visible_evacuee_target = 6

cluster_size = 2  # Radius of a normal cluster, giving a 5x5 block.

drone_vision_radius = 20
evacuee_vision_radius = 20
evacuee_exit_vision_radius = 20
evacuee_blockage_vision_radius = 10
q_table_path = str(PROJECT_ROOT / "models" / "evacuee_q_table.npy")
drone_model_path = str(PROJECT_ROOT / "models" / "bestModelDNQNEW.pt")

camera_offset_x = 0
camera_offset_y = 0

door_flow_enabled = True
door_flow_smoothing = 0.1
door_congestion_ticks = 8
door_congestion_streak = 3
door_congestion_min_people = 4
door_reroute_enabled = True
flow_forecast_interval = 10
reroute_min_gain = 3
min_ticks_between_reroutes = 20

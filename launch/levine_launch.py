import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

MODELS = {'ftfilter': 'ft_filter', 'ftcontrol': 'ft_control', 'scratch': 'scratch'}

ARGS = [
    ('model', 'ftfilter'),
    ('use_filter', 'true'),
    ('max_speed', '1'),
    ('pt_path', ''),
    ('ckpt_dir', ''),
]


def _setup(context):
    a = {n: LaunchConfiguration(n).perform(context) for n, _ in ARGS}

    pt_path = a['pt_path']
    if pt_path:
        if not os.path.isfile(pt_path):
            raise RuntimeError(f"pt_path not found: {pt_path}")
    else:
        from ament_index_python.packages import get_package_share_directory
        from robustness_eval_racer import checkpoints
        model = a['model'].lower()
        if model not in MODELS:
            raise RuntimeError(f"model must be one of {list(MODELS)}, got '{a['model']}'")
        ckpt_dir = a['ckpt_dir'] or os.path.join(get_package_share_directory('robustness_eval_racer'), 'checkpoints')
        found = checkpoints.find(ckpt_dir)
        if MODELS[model] not in found:
            raise RuntimeError(f"no '{model}' checkpoint found in {ckpt_dir}")
        pt_path = found[MODELS[model]]

    use_filter = a['use_filter'].lower() in ('1', 'true', 'yes', 'on')
    max_speed = float(a['max_speed'])
    print(f"[policy_launch] model={os.path.basename(pt_path)} use_filter={use_filter} max_speed={max_speed}")

    return [Node(
        package='robustness_eval_racer',
        executable='policy_node',
        name='robustness_policy',
        output='screen',
        parameters=[{
            'sim': True,
            'pt_path': pt_path,
            'use_filter': use_filter,
            'max_speed': max_speed,
            'centerline_csv': 'none',     # no centreline for this map; only used by the AEB opponent check
            'use_opp_odom': False,        # solo run
        }],
    )]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(n, default_value=d) for n, d in ARGS] + [OpaqueFunction(function=_setup)])
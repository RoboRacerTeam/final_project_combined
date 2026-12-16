import os
from glob import glob
from setuptools import setup

package_name = 'robustness_eval_racer'

setup(
    name=package_name,
    version='2.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'maps'), glob('maps/*')),
        (os.path.join('share', package_name, 'checkpoints'), glob('checkpoints/*.pt') + glob('checkpoints/*.npz')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sky',
    maintainer_email='sky@example.com',
    description='Robustness evaluation (friction / unseen maps) of scratch / FT-control / FT-filter PPO arms in f1tenth_gym_ros',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'run_eval = robustness_eval_racer.runner:main',
            'eval_bridge = robustness_eval_racer.eval_bridge:main',
            'policy_node = robustness_eval_racer.policy_node:main',
            'gap_follow_node = robustness_eval_racer.gap_follow_node:main',
            'episode_manager = robustness_eval_racer.episode_manager:main',
            'identify_ckpt = robustness_eval_racer.checkpoints:main',
            'show_results = robustness_eval_racer.show_results:main',
        ],
    },
)

"""Installation script for Parkour MJLab training and deployment."""

from setuptools import find_packages, setup


setup(
    name="parkour_mjlab",
    version="0.1.0",
    packages=find_packages(include=("src", "src.*", "deploy", "deploy.*")),
    # Asset globs below are explicit; disabling automatic discovery prevents
    # setuptools from treating the XML/mesh directories as Python namespaces.
    include_package_data=False,
    package_data={
        "deploy.php.sim2sim": ["assets/*.xml", "README.md"],
        "src.tasks.php": ["README.md"],
        "src.tasks.cref.sensors": ["SOURCE.md", "INSTINCTMJ_LICENSE", "PBFM_LICENSE"],
        "src.assets.motions.g1": ["*.npz", "*.json"],
        "src.assets.robots.unitree_g1": [
            "LICENSE",
            "xmls/*.xml",
            "xmls/assets/*.STL",
            "xmls/assets/*.obj",
        ],
        "deploy.cref": [
            "bundles/v2_model_46000/manifest.json",
            "bundles/v2_model_46000/policy.onnx",
            "bundles/v2_model_46000/robot.zip",
        ],
        "deploy.cref.sim2sim": ["assets/*.xml", "requirements.txt"],
        "deploy.cref.sim2real": ["g1_real.json", "requirements.txt", "README.md"],
        "deploy.pie.sim2sim": ["assets/*.xml"],
        "src.assets.robots.unitree_go2": [
            "xmls/*.xml",
            "xmls/assets/*.obj",
        ],
    },
    install_requires=[
        "mjlab==1.2.0",
        "mujoco==3.5.0",
        "mujoco-warp==3.5.0",
        "warp-lang==1.12.1",
        "numpy",
        "onnxruntime",
        "onnx",
        "PyYAML",
        "prettytable",
        "pygame>=2.6",
        "scipy",
        "torchrunx",
        "tyro",
        "wandb",
        "swanlab==0.10.3",
    ],
    extras_require={"test": ["pytest", "ruff"]},
)

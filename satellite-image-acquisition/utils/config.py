import os
import yaml

_SENTINEL_SECTIONS = ("sentinel", "sentinel1_grd", "sentinel1_slc")

def _read_env(env_path):
    values = {}
    try:
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                values[key.strip()] = val.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return values

def load_config(config_path='config.yaml', override_values=None):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if override_values is not None:
        for key in override_values.keys():
            if key in config.keys():
                config[key] = override_values[key]

    env_path = os.path.join(os.path.dirname(os.path.abspath(config_path)), ".env")
    env = _read_env(env_path)

    access_key = env.get("EODATA_ACCESS_KEY", "")
    secret_key = env.get("EODATA_SECRET_KEY", "")

    for section in _SENTINEL_SECTIONS:
        if section in config:
            config[section]["access_key"] = access_key
            config[section]["secret_key"] = secret_key

    if "output" in config and config["output"].get("s3"):
        s3_cfg = config["output"]["s3"]
        if env.get("S3_OUTPUT_ACCESS_KEY"):
            s3_cfg["access_key"] = env["S3_OUTPUT_ACCESS_KEY"]
        if env.get("S3_OUTPUT_SECRET_KEY"):
            s3_cfg["secret_key"] = env["S3_OUTPUT_SECRET_KEY"]

    return config
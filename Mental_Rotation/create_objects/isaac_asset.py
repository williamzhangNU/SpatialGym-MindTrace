import os

# 内置资产名到相对路径（相对于 omni.replicator.core 包目录）
BUILTIN_ASSETS = {
    "rocket": ("scripts", "data", "assets", "rocket.usd"),
    "variant": ("scripts", "data", "assets", "variant.usd"),
}

# 内置资产默认缩放（这些 USD 多为厘米单位、Y-up，在 1m 场景中会很小，需放大才能看清）
DEFAULT_SCALE_BY_ASSET = {
    "rocket": (0.5, 0.5, 0.5),
    "variant": (0.5, 0.5, 0.5),
}


def get_builtin_asset_path(asset_name: str = "rocket") -> str:
    """
    返回 Isaac Sim 自带的某个 USD 资产的绝对路径。

    Args:
        asset_name: 内置资产名，当前支持 "rocket"、"variant"。

    Returns:
        该 USD 文件的绝对路径。

    Raises:
        KeyError: asset_name 不在 BUILTIN_ASSETS 中。
        FileNotFoundError: 解析后的路径在磁盘上不存在。
    """
    if asset_name not in BUILTIN_ASSETS:
        raise KeyError(f"未知内置资产: {asset_name}，可选: {list(BUILTIN_ASSETS.keys())}")

    import omni.replicator.core as rep
    rep_package_dir = os.path.dirname(os.path.abspath(rep.__file__))
    rel_parts = BUILTIN_ASSETS[asset_name]
    path = os.path.join(rep_package_dir, *rel_parts)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"内置资产文件不存在: {path}")
    return path


def create_one_isaac_asset(
    world,
    asset_name: str = "rocket",
    prim_path: str = "/World/IsaacAsset_0",
    name: str = "isaac_asset_0",
    base_height: float = 1.0,
    scale=None,
):
    """
    在场景中加载一个 Isaac Sim 自带物体，并返回可被旋转的 prim 列表。

    内置资产多为厘米单位，会使用默认放大缩放以便在 1m 场景中可见；
    传入 scale 可覆盖默认缩放。

    Args:
        world: World 对象
        asset_name: 内置资产名，如 "rocket"
        prim_path: 该物体在 stage 上的 prim 路径
        name: 物体在 scene 中的短名称
        base_height: 物体底面高度（z）
        scale: 可选 (sx, sy, sz) 本地缩放；None 时使用该资产的默认缩放

    Returns:
        list: 包含一个 SingleXFormPrim 的列表，可直接传给 rotation_utils.rotate_objects()。
    """
    from .objaverse_plus import create_one_objaverse_object

    usd_path = get_builtin_asset_path(asset_name)
    if scale is None and asset_name in DEFAULT_SCALE_BY_ASSET:
        scale = DEFAULT_SCALE_BY_ASSET[asset_name]
    return create_one_objaverse_object(
        world,
        usd_path=usd_path,
        prim_path=prim_path,
        name=name,
        base_height=base_height,
        scale=scale,
    )

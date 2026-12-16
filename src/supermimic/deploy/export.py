"""Compatibility entry point for the offline checkpoint exporter.

The training implementation is loaded only when an export API is requested.
"""


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    from supermimic.training import deploy_export

    return getattr(deploy_export, name)


if __name__ == "__main__":
    from supermimic.training.deploy_export import Args, main, tyro

    main(tyro.cli(Args))

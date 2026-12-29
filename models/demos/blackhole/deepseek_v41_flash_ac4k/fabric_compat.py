# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the model's Fabric connection arguments across TTNN versions."""


def _mesh_scoped(api):
    # The release moved connection setup, link queries and kernel defines together.
    setup = getattr(api, "setup_routing_plane_connection", None)
    return (getattr(setup, "__doc__", None) or "").lstrip().startswith("setup_routing_plane_connection(mesh_device")


def mesh_args(api, mesh):
    """Leading arguments for the loaded TTNN Fabric bindings, resolved before route planning."""
    return (mesh,) if _mesh_scoped(api) else ()

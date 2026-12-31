# SPDX-License-Identifier: Apache-2.0
"""Ownership of EP32 prepared programs and the semaphores referenced by their traces."""


class Ep32Workspace:
    """Share address-patched plans on one mesh. No model weights or request data live here.

    A standalone call without a binding uses the mesh lifetime. Model owners
    acquire before building layers and release after synchronizing their last
    trace. The last owner drops only the cache created by those bindings.
    """

    def __init__(self):
        self.users = 1
        self.layouts = {}
        self.gathers = {}
        self.networks = {}
        self.programs = {}
        self.ring = None

    @classmethod
    def acquire(cls, mesh):
        cache = getattr(mesh, "_ac4k_ep32_workspace", None)
        if cache is None:
            cache = mesh._ac4k_ep32_workspace = cls()
        else:
            cache.users += 1
        return cache

    def release(self, mesh):
        if getattr(mesh, "_ac4k_ep32_workspace", None) is not self:
            raise RuntimeError("The EP32 workspace is not bound to this mesh")
        self.users -= 1
        if self.users == 0:
            del mesh._ac4k_ep32_workspace
            self.layouts.clear()
            self.gathers.clear()
            self.networks.clear()
            self.programs.clear()
            self.ring = None


def workspace(mesh):
    cache = getattr(mesh, "_ac4k_ep32_workspace", None)
    return Ep32Workspace.acquire(mesh) if cache is None else cache

"""
PixelFluid — Unified Python Edition
Single-file version for PyPI and iSH compatibility.
This merges all modules into one file:
    - Core math
    - Particles
    - Fluid solver
    - Grid
    - Collision
    - Integrators
    - R15 skeleton rig
    - Utility helpers
Author: You
"""

# =============================================================================
# BASIC MATH UTILITIES
# =============================================================================

import math
import random

class Vec2:
    __slots__ = ("x", "y")

    def __init__(self, x=0.0, y=0.0):
        self.x = float(x)
        self.y = float(y)

    def __add__(self, o): return Vec2(self.x + o.x, self.y + o.y)
    def __sub__(self, o): return Vec2(self.x - o.x, self.y - o.y)
    def __mul__(self, k): return Vec2(self.x * k, self.y * k)
    def __truediv__(self, k): return Vec2(self.x / k, self.y / k)

    def dot(self, o): return self.x * o.x + self.y * o.y
    def length(self): return math.sqrt(self.x*self.x + self.y*self.y)
    def normalize(self):
        l = self.length()
        return Vec2(self.x/l, self.y/l) if l != 0 else Vec2(0, 0)

    def copy(self): return Vec2(self.x, self.y)

    def __repr__(self): return f"Vec2({self.x}, {self.y})"

# =============================================================================
# PARTICLE REPRESENTATION
# =============================================================================

class FluidParticle:
    __slots__ = ("pos", "vel", "acc", "density", "pressure", "mass")

    def __init__(self, x, y, mass=1.0):
        self.pos = Vec2(x, y)
        self.vel = Vec2(0, 0)
        self.acc = Vec2(0, 0)
        self.mass = mass
        self.density = 0.0
        self.pressure = 0.0

    def __repr__(self):
        return f"FluidParticle(pos={self.pos}, vel={self.vel})"

# =============================================================================
# SPH KERNEL FUNCTIONS (Smooth Particle Hydrodynamics)
# =============================================================================

class Kernel:
    def __init__(self, h):
        self.h = float(h)
        self.h2 = h*h
        self.poly6_const = 315 / (64 * math.pi * h**9)
        self.spiky_const = -45 / (math.pi * h**6)
        self.visc_const = 45 / (math.pi * h**6)

    def poly6(self, r2):
        if r2 >= self.h2:
            return 0.0
        diff = self.h2 - r2
        return self.poly6_const * diff * diff * diff

    def spiky_grad(self, r_vec):
        r = r_vec.length()
        if r <= 0 or r >= self.h:
            return Vec2(0, 0)
        val = self.spiky_const * (self.h - r)**2 / r
        return Vec2(r_vec.x * val, r_vec.y * val)

    def visc_laplacian(self, r):
        if r >= self.h:
            return 0.0
        return self.visc_const * (self.h - r)

# =============================================================================
# GRID FOR NEIGHBOR SEARCH
# =============================================================================

class UniformGrid:
    def __init__(self, cell_size):
        self.cell_size = float(cell_size)
        self.cells = {}

    def clear(self):
        self.cells.clear()

    def key(self, pos):
        return (int(pos.x // self.cell_size), int(pos.y // self.cell_size))

    def add(self, particle):
        k = self.key(particle.pos)
        if k not in self.cells:
            self.cells[k] = []
        self.cells[k].append(particle)

    def query(self, pos):
        cx, cy = self.key(pos)
        neighbors = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell = self.cells.get((cx+dx, cy+dy), [])
                neighbors.extend(cell)
        return neighbors

# =============================================================================
# FLUID SOLVER (SPH IMPLEMENTATION)
# =============================================================================

class FluidSolver:
    def __init__(self, smoothing=16, rest_density=1000.0, stiffness=800.0, viscosity=2.0):
        self.h = smoothing
        self.k_rest_density = rest_density
        self.k_stiffness = stiffness
        self.k_viscosity = viscosity

        self.particles = []
        self.grid = UniformGrid(cell_size=smoothing)
        self.kernel = Kernel(h=smoothing)

        self.gravity = Vec2(0, 300.0)
        self.time_step = 0.008

    # -----------------------------------------
    # Add particles
    # -----------------------------------------

    def add_particle(self, x, y):
        self.particles.add(FluidParticle(x, y))

    def add_particle_obj(self, p):
        self.particles.append(p)

    # -----------------------------------------
    # Simulation steps
    # -----------------------------------------

    def compute_density_pressure(self):
        for p in self.particles:
            neighbors = self.grid.query(p.pos)
            d = 0.0

            for n in neighbors:
                r = (p.pos - n.pos)
                d += n.mass * self.kernel.poly6(r.x*r.x + r.y*r.y)

            p.density = d
            p.pressure = self.k_stiffness * (d - self.k_rest_density)

    def compute_forces(self):
        for p in self.particles:
            f_pressure = Vec2(0, 0)
            f_viscosity = Vec2(0, 0)

            neighbors = self.grid.query(p.pos)
            for n in neighbors:
                if n is p:
                    continue

                r = p.pos - n.pos
                dist = r.length()

                # Pressure force
                grad = self.kernel.spiky_grad(r)
                f_pressure += grad * (-n.mass * (p.pressure + n.pressure) / (2 * n.density))

                # Viscosity
                visc = n.mass * (n.vel - p.vel) * (self.kernel.visc_laplacian(dist) / n.density)
                f_viscosity += visc

            # Combine
            p.acc = (f_pressure + f_viscosity * self.k_viscosity + self.gravity) / p.density

    def integrate(self):
        dt = self.time_step
        for p in self.particles:
            p.vel = p.vel + p.acc * dt
            p.pos = p.pos + p.vel * dt

    def update_grid(self):
        self.grid.clear()
        for p in self.particles:
            self.grid.add(p)

    # -----------------------------------------
    # Full simulation step
    # -----------------------------------------

    def step(self):
        self.update_grid()
        self.compute_density_pressure()
        self.compute_forces()
        self.integrate()

# =============================================================================
# SIMPLE R15-LIKE RIG (FOR COMPATIBILITY)
# =============================================================================

class R15Bone:
    def __init__(self, name, x=0, y=0):
        self.name = name
        self.pos = Vec2(x, y)

class R15Rig:
    def __init__(self):
        self.bones = {
            "head": R15Bone("head"),
            "torso": R15Bone("torso"),
            "l_arm": R15Bone("l_arm"),
            "r_arm": R15Bone("r_arm"),
            "l_leg": R15Bone("l_leg"),
            "r_leg": R15Bone("r_leg"),
        }

    def set_bone(self, name, x, y):
        if name in self.bones:
            self.bones[name].pos = Vec2(x, y)

    def get_bone(self, name):
        return self.bones.get(name)

# =============================================================================
# PIXELFLUID HIGH-LEVEL WRAPPER
# =============================================================================

class PixelFluid:
    def __init__(self):
        self.solver = FluidSolver()
        self.rig = R15Rig()

    def spawn_fluid_block(self, x, y, w, h, spacing=8):
        for i in range(w):
            for j in range(h):
                px = x + i * spacing
                py = y + j * spacing
                self.solver.add_particle_obj(FluidParticle(px, py))

    def step(self):
        self.solver.step()

# =============================================================================
# END OF FILE
# =============================================================================
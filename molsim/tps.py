"""Lightweight Transition Path Sampling (TPS) engine and analysis tools.

Provides a self-contained, cross-platform implementation of flexible-length
one-way and two-way shooting TPS using OpenMM directly (without OpenPathSampling or
openmmtools), together with fast path-tree, path-density, and committor
analysis utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Collective variables & periodic stable-state volumes
# ---------------------------------------------------------------------------


def compute_dihedral(positions: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    """Compute dihedral angle(s) in radians in [-pi, pi] using the IUPAC sign convention.

    Parameters
    ----------
    positions : np.ndarray
        Atomic coordinates in nm, shape ``(n_atoms, 3)`` or ``(n_frames, n_atoms, 3)``.
    indices : Sequence[int]
        Four atom indices ``(i, j, k, l)`` defining the dihedral.

    Returns
    -------
    np.ndarray or float
        Dihedral angle(s) in radians (scalar float for a single frame, 1D array for a trajectory).
    """
    pos = np.asarray(positions, dtype=np.float64)
    single = pos.ndim == 2
    if single:
        pos = pos[np.newaxis, :, :]

    i, j, k, l = indices
    b0 = -(pos[:, j] - pos[:, i])
    b1 = pos[:, k] - pos[:, j]
    b2 = pos[:, l] - pos[:, k]

    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1

    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    angle = np.arctan2(y, x)
    return float(angle[0]) if single else angle


class DihedralCV:
    """Callable dihedral collective variable (in radians)."""

    def __init__(self, name: str, indices: Sequence[int]):
        if len(indices) != 4:
            raise ValueError("A dihedral collective variable requires exactly 4 atom indices.")
        self.name = str(name)
        self.indices = tuple(int(i) for i in indices)

    def __call__(self, obj: Union["Trajectory", np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(obj, Trajectory):
            if obj.positions is not None:
                return compute_dihedral(obj.positions, self.indices)
            if self.name == "phi" and obj.phi is not None:
                return obj.phi
            if self.name == "psi" and obj.psi is not None:
                return obj.psi
            raise ValueError(f"Trajectory has no coordinates or cached '{self.name}' values.")
        return compute_dihedral(obj, self.indices)

    def __repr__(self) -> str:
        return f"DihedralCV(name={self.name!r}, indices={self.indices!r})"


class PeriodicState:
    """Stable state defined as the intersection of periodic intervals on CVs.

    Supports ``&`` to intersect multiple periodic CV intervals, e.g.::

        C_7eq = (
            PeriodicState(phi, -np.pi, 0.0)
            & PeriodicState(psi, np.deg2rad(100), np.deg2rad(200))
        ).named("C_7eq")
    """

    def __init__(
        self,
        cv: Optional[DihedralCV] = None,
        min_val: float = -np.pi,
        max_val: float = np.pi,
        period: float = 2.0 * np.pi,
        name: str = "",
        _conditions: Optional[List[Tuple[DihedralCV, float, float, float]]] = None,
    ):
        if _conditions is not None:
            self.conditions = list(_conditions)
        else:
            if cv is None:
                raise ValueError("cv must be provided.")
            self.conditions = [(cv, float(min_val), float(max_val), float(period))]
        self.name = name

    def __and__(self, other: "PeriodicState") -> "PeriodicState":
        combined = PeriodicState(_conditions=self.conditions + other.conditions)
        names = [state.name for state in (self, other) if getattr(state, "name", None)]
        if names:
            combined.name = " and ".join(names)
        return combined

    def named(self, name: str) -> "PeriodicState":
        self.name = str(name)
        return self

    def contains(self, positions: Union["Trajectory", np.ndarray]) -> Union[bool, np.ndarray]:
        """Return whether frame(s) lie inside the state volume."""
        if isinstance(positions, Trajectory):
            pos: Union[Trajectory, np.ndarray] = positions
            single = False
        else:
            pos = np.asarray(positions)
            single = pos.ndim == 2
        mask: Union[bool, np.ndarray] = True
        for cv, lo, hi, period in self.conditions:
            val = cv(pos)
            # Periodic interval [lo, hi] modulo period (supports wrapped hi < lo and full period)
            if hi - lo >= period:
                in_interval: Union[bool, np.ndarray] = True if np.isscalar(val) else np.ones_like(val, dtype=bool)
            else:
                width = (hi - lo) % period
                in_interval = ((val - lo) % period) <= width
            mask = mask & in_interval
        return bool(mask) if single else np.asarray(mask, dtype=bool)

    def __call__(self, positions: Union["Trajectory", np.ndarray]) -> Union[bool, np.ndarray]:
        return self.contains(positions)

    def __repr__(self) -> str:
        return f"PeriodicState(name={self.name!r}, n_conditions={len(self.conditions)})"


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _molecule_view(positions_nm: np.ndarray, pdb_file: Union[str, Path], width: int = 640, height: int = 420):
    """A ``pyiraspa`` viewer (balls and sticks) of positions with shape (frames, atoms, 3) or (atoms, 3) in nm.

    The elements, atom names and residue names are those of the PDB file. The viewer is plain HTML in the output
    of the cell (no notebook widget) and needs WebGPU, which Visual Studio Code has.
    """
    import openmm.app as app
    import pyiraspa

    atoms = list(app.PDBFile(str(pdb_file)).topology.atoms())
    positions = 10.0 * np.asarray(positions_nm, dtype=np.float64)  # nm -> Angstrom
    if positions.ndim == 2:
        positions = positions[np.newaxis]
    if positions.ndim != 3 or positions.shape[1] != len(atoms):
        raise ValueError(f"The positions do not have the {len(atoms)} atoms of {pdb_file}.")
    viewer = pyiraspa.view(width=width, height=height)
    viewer.addPositions(
        positions,
        [atom.element.symbol if atom.element is not None else "X" for atom in atoms],
        labels=[atom.name for atom in atoms],
        resnames=[atom.residue.name for atom in atoms],
        precision="f32",
    )
    viewer.setRepresentationStyle("default")  # iRASPA balls-and-sticks
    viewer.setMultisampling()  # smooth edges (anti-aliasing)
    if len(positions) > 1:
        viewer.setFPS(10)
        viewer.setLoop(True)
        viewer.setPlaybackControls(True)
    viewer.zoomTo()
    return viewer


# ---------------------------------------------------------------------------
# Trajectory container
# ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    """Container for a TPS trajectory (either with full atomic coordinates or cached CVs)."""

    frame_ids: np.ndarray
    phi: Optional[np.ndarray] = None
    psi: Optional[np.ndarray] = None
    positions: Optional[np.ndarray] = None  # (n_frames, n_atoms, 3) in nm
    velocities: Optional[np.ndarray] = None  # (n_frames, n_atoms, 3) in nm/ps
    box_vectors: Optional[np.ndarray] = None  # (n_frames, 3, 3) in nm
    pdb_file: Optional[str] = None
    timestep_ps: float = 0.02

    def __len__(self) -> int:
        return len(self.frame_ids)

    @classmethod
    def load_npz(cls, npz_file: Union[str, Path], pdb_file: Optional[Union[str, Path]] = None) -> "Trajectory":
        """Load an initial or saved trajectory from an ``.npz`` file."""
        data = np.load(npz_file)
        positions = data["positions"]
        velocities = data["velocities"] if "velocities" in data else None
        box_vectors = data["box_vectors"] if "box_vectors" in data else None
        timestep_ps = float(data["timestep_ps"]) if "timestep_ps" in data else 0.02
        frame_ids = (
            data["frame_ids"].astype(np.int32)
            if "frame_ids" in data
            else np.arange(len(positions), dtype=np.int32)
        )
        phi = data["phi"] if "phi" in data else None
        psi = data["psi"] if "psi" in data else None
        return cls(
            frame_ids=frame_ids,
            phi=phi,
            psi=psi,
            positions=positions,
            velocities=velocities,
            box_vectors=box_vectors,
            pdb_file=str(pdb_file) if pdb_file is not None else None,
            timestep_ps=timestep_ps,
        )

    def view(self, pdb_file: Optional[Union[str, Path]] = None, width: int = 640, height: int = 420):
        """Return a ``pyiraspa`` viewer of the frames (requires stored positions and a PDB file for the atoms).

        The molecule is shown as balls and sticks; a trajectory of more than one frame gets playback controls.
        Click on an atom to see its name and residue.
        """
        if self.positions is None:
            raise ValueError("This trajectory does not store atomic coordinates.")
        pdb = pdb_file or self.pdb_file
        if pdb is None:
            raise ValueError("A pdb_file must be provided for the elements and the names of the atoms.")
        return _molecule_view(self.positions, pdb, width, height)


# ---------------------------------------------------------------------------
# OpenMM time-reversible VVVR Langevin engine
# ---------------------------------------------------------------------------


def create_vvvr_integrator(
    temperature_K: float = 300.0,
    friction_per_ps: float = 1.0,
    timestep_fs: float = 2.0,
    constraint_tolerance: float = 1e-5,
):
    """Create a time-reversible Velocity Verlet with Velocity Randomization (VVVR / OBABO) integrator.

    Uses OpenMM's native ``CustomIntegrator`` (no ``openmmtools`` dependency) so that
    positions and velocities are synchronized and reversing velocities ``v -> -v``
    generates valid time-reversed Langevin paths.
    """
    import openmm as mm
    import openmm.unit as unit

    kB = unit.BOLTZMANN_CONSTANT_kB * unit.AVOGADRO_CONSTANT_NA
    kT = (kB * temperature_K * unit.kelvin).value_in_unit(unit.kilojoule_per_mole)
    dt_ps = timestep_fs * 1e-3
    a = float(np.exp(-0.5 * friction_per_ps * dt_ps))
    b = float(np.sqrt(1.0 - a * a))

    integrator = mm.CustomIntegrator(dt_ps * unit.picosecond)
    integrator.addGlobalVariable("a", a)
    integrator.addGlobalVariable("b", b)
    integrator.addGlobalVariable("kT", kT)
    integrator.addPerDofVariable("x1", 0.0)

    # O: half-step velocity randomization
    integrator.addUpdateContextState()
    integrator.addComputePerDof("v", "a * v + b * sqrt(kT / m) * gaussian")
    integrator.addConstrainVelocities()
    # B: half-step velocity update
    integrator.addComputePerDof("v", "v + 0.5 * dt * f / m")
    integrator.addConstrainVelocities()
    # A: full-step position update + SHAKE/RATTLE constraint projection
    # (the velocity is corrected with the constraint displacement only, v + (x - x1) / dt, instead of (x - x_old) / dt:
    # subtracting two nearby full coordinates loses precision in single precision)
    integrator.addComputePerDof("x", "x + dt * v")
    integrator.addComputePerDof("x1", "x")
    integrator.addConstrainPositions()
    integrator.addComputePerDof("v", "v + (x - x1) / dt")
    # B: second half-step velocity update
    integrator.addComputePerDof("v", "v + 0.5 * dt * f / m")
    integrator.addConstrainVelocities()
    # O: second half-step velocity randomization
    integrator.addComputePerDof("v", "a * v + b * sqrt(kT / m) * gaussian")
    integrator.addConstrainVelocities()

    integrator.setConstraintTolerance(constraint_tolerance)
    return integrator


def _openmm_seed(seed: int) -> int:
    """Map a seed to 1 ... 2**31 - 2 for OpenMM: OpenMM seeds are 32-bit integers, and a seed of 0 means "choose a
    random seed". Seeds 1 ... 2**31 - 2 are unchanged."""
    return int(seed) % (2**31 - 1) or 1


class OpenMMEngine:
    """Thin OpenMM wrapper for flexible-length TPS shooting.

    If the PDB file defines a periodic box, the system is simulated with periodic boundary
    conditions and PME electrostatics. Otherwise the molecule is simulated in vacuum without
    a cutoff; all box vectors are then stored as zeros.

    ``n_frames_max`` is the maximum length of a path (in frames, including the shooting frame and the
    part of the old path that is kept). The shooting moves only generate as many new frames as fit
    within this length, and a trial path that does not reach a state within it is rejected: the path
    ensemble then contains all paths up to this length, also for the reverse moves (detailed balance).
    """

    def __init__(
        self,
        pdb_file: Union[str, Path],
        forcefield_files: Sequence[str] = ("amber96.xml", "tip3p.xml"),
        temperature_K: float = 300.0,
        friction_per_ps: float = 1.0,
        timestep_fs: float = 2.0,
        n_steps_per_frame: int = 10,
        n_frames_max: int = 2000,
        nonbonded_cutoff_nm: float = 1.0,
        ewald_error_tolerance: float = 5e-4,
        platform_name: Optional[str] = "CPU",
        seed: Optional[int] = None,
    ):
        import openmm as mm
        from openmm import app
        import openmm.unit as unit

        self.pdb_file = str(pdb_file)
        self.temperature_K = float(temperature_K)
        self.friction_per_ps = float(friction_per_ps)
        self.timestep_fs = float(timestep_fs)
        self.n_steps_per_frame = int(n_steps_per_frame)
        self.n_frames_max = int(n_frames_max)
        self.snapshot_timestep_ps = (self.timestep_fs * self.n_steps_per_frame) * 1e-3

        pdb = app.PDBFile(self.pdb_file)
        self.openmm_topology = pdb.topology
        self.periodic = self.openmm_topology.getPeriodicBoxVectors() is not None
        forcefield = app.ForceField(*forcefield_files)
        if self.periodic:
            self.system = forcefield.createSystem(
                topology=self.openmm_topology,
                nonbondedMethod=app.PME,
                nonbondedCutoff=nonbonded_cutoff_nm * unit.nanometers,
                constraints=app.HBonds,
                rigidWater=True,
                ewaldErrorTolerance=ewald_error_tolerance,
            )
        else:
            self.system = forcefield.createSystem(
                topology=self.openmm_topology,
                nonbondedMethod=app.NoCutoff,
                constraints=app.HBonds,
            )
        self.platform_name = platform_name
        self.context = None
        self._create_context(seed)

    def _create_context(self, seed: Optional[int]) -> None:
        import openmm as mm

        self.integrator = create_vvvr_integrator(
            temperature_K=self.temperature_K,
            friction_per_ps=self.friction_per_ps,
            timestep_fs=self.timestep_fs,
        )
        # OpenMM chooses a new random seed for every Context when the seed is 0 (the default): an explicit seed is
        # therefore mapped to 1 ... 2**31 - 2 (see _openmm_seed), so that also seed=0 gives a reproducible run
        if seed is not None:
            self.integrator.setRandomNumberSeed(_openmm_seed(seed))
        if self.platform_name is not None:
            platform = mm.Platform.getPlatformByName(self.platform_name)
            # A single thread is fastest for a molecule in vacuum and makes the run reproducible
            properties = {"Threads": "1"} if self.platform_name == "CPU" and not self.periodic else {}
            self.context = mm.Context(self.system, self.integrator, platform, properties)
        else:
            self.context = mm.Context(self.system, self.integrator)

    def set_random_seed(self, seed: Optional[int]) -> None:
        """Seed the random numbers of the Langevin dynamics (the noise of the integrator).

        OpenMM only uses the seed of an integrator when a Context is created, so the Context is created again
        (positions, velocities and box vectors are kept when they have been set). ``seed=None`` does nothing.
        A seeded run is reproducible on the same platform and OpenMM version (on the CPU platform with one thread).
        """
        if seed is None:
            return
        state = None
        try:
            state = self.context.getState(getPositions=True, getVelocities=True)
        except Exception:  # positions have not been set yet
            pass
        # the same seed as OpenMMEngine(seed=...) (_create_context maps it with _openmm_seed)
        self._create_context(seed)
        if state is not None:
            self.context.setState(state)

    def _set_box_vectors(self, box_vectors: Optional[np.ndarray]) -> None:
        import openmm as mm
        import openmm.unit as unit

        if not self.periodic or box_vectors is None:
            return
        box_nm = np.asarray(box_vectors, dtype=np.float64)
        # A box of zeros is the placeholder for "no box" (a trajectory without box vectors): the context keeps its
        # current periodic box (the one of the PDB file). Setting a zero box would raise an OpenMMException.
        if not np.any(box_nm):
            return
        self.context.setPeriodicBoxVectors(
            mm.Vec3(*box_nm[0]) * unit.nanometer,
            mm.Vec3(*box_nm[1]) * unit.nanometer,
            mm.Vec3(*box_nm[2]) * unit.nanometer,
        )

    def draw_velocities(
        self,
        position: np.ndarray,
        box_vectors: Optional[np.ndarray],
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Draw fresh Maxwell-Boltzmann velocities (in nm/ps, consistent with the constraints) for a configuration."""
        import openmm.unit as unit

        self._set_box_vectors(box_vectors)
        self.context.setPositions(np.asarray(position, dtype=np.float64) * unit.nanometer)
        if seed is None:
            self.context.setVelocitiesToTemperature(self.temperature_K * unit.kelvin)
        else:
            self.context.setVelocitiesToTemperature(self.temperature_K * unit.kelvin, _openmm_seed(seed))
        st = self.context.getState(getVelocities=True)
        return st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond).astype(np.float32)

    def shoot_segment(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        box_vectors: Optional[np.ndarray],
        states: Sequence[PeriodicState],
        direction: int,
        max_frames: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[PeriodicState]]:
        """Integrate forward (``direction=+1``) or backward (``direction=-1``) until hitting a state.

        At most ``max_frames`` frames are generated (default ``n_frames_max``); a shooting move passes
        the number of frames that still fit in a path of ``n_frames_max`` frames. ``hit_state`` is None
        if no state is reached within this number of frames.

        Returns ``(positions, velocities, box_vectors, hit_state)`` for the newly generated
        frames (excluding the shooting frame itself), always oriented in forward time.
        """
        import openmm.unit as unit

        pos_nm = np.asarray(position, dtype=np.float64)
        vel_nm_ps = np.asarray(velocity, dtype=np.float64) * float(direction)

        self._set_box_vectors(box_vectors)
        self.context.setPositions(pos_nm * unit.nanometer)
        self.context.setVelocities(vel_nm_ps * (unit.nanometer / unit.picosecond))

        seg_pos: List[np.ndarray] = []
        seg_vel: List[np.ndarray] = []
        seg_box: List[np.ndarray] = []
        hit_state: Optional[PeriodicState] = None

        if max_frames is None:
            max_frames = self.n_frames_max
        for _ in range(max(int(max_frames), 0)):
            self.integrator.step(self.n_steps_per_frame)
            st = self.context.getState(getPositions=True, getVelocities=True)
            p = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float32)
            v = st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond).astype(np.float32)
            if self.periodic:
                b = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float32)
            else:
                b = np.zeros((3, 3), dtype=np.float32)

            seg_pos.append(p)
            seg_vel.append(v * float(direction))  # restore forward-time velocity sign
            seg_box.append(b)

            for state in states:
                if state.contains(p):
                    hit_state = state
                    break
            if hit_state is not None:
                break

        if not seg_pos:
            empty_p = np.empty((0,) + pos_nm.shape, dtype=np.float32)
            empty_b = np.empty((0, 3, 3), dtype=np.float32)
            return empty_p, empty_p.copy(), empty_b, None

        out_pos = np.stack(seg_pos, axis=0)
        out_vel = np.stack(seg_vel, axis=0)
        out_box = np.stack(seg_box, axis=0)
        if direction == -1:
            out_pos = out_pos[::-1].copy()
            out_vel = out_vel[::-1].copy()
            out_box = out_box[::-1].copy()

        return out_pos, out_vel, out_box, hit_state


# ---------------------------------------------------------------------------
# Flexible-length one-way shooting TPS sampler & results
# ---------------------------------------------------------------------------


def default_acceptance_probability(old_length: int, new_length: int) -> float:
    """Metropolis acceptance probability for flexible-length one-way and two-way shooting.

    With uniform shooting-point selection over the ``L - 2`` interior frames
    (excluding the two endpoint frames inside states A and B), detailed balance
    requires ``min(1, (L_old - 2) / (L_new - 2))``. A new path without interior frames
    (``L_new <= 2``) cannot be shot from, so that the reverse move is impossible: it is rejected.
    (A trial path always contains the shooting point, which is an interior frame, so this does not happen in
    practice.)
    """
    if new_length <= 2:
        return 0.0
    return min(1.0, (old_length - 2) / (new_length - 2))


class FlexibleTPS:
    """Flexible-length one-way or two-way shooting Transition Path Sampling simulator."""

    def __init__(
        self,
        engine: OpenMMEngine,
        initial_state: PeriodicState,
        final_state: PeriodicState,
        phi_cv: DihedralCV,
        psi_cv: DihedralCV,
        acceptance_fn: Callable[[int, int], float] = default_acceptance_probability,
    ):
        self.engine = engine
        self.initial_state = initial_state
        self.final_state = final_state
        self.phi_cv = phi_cv
        self.psi_cv = psi_cv
        self.acceptance_fn = acceptance_fn

    def verify_initial_trajectory(self, traj: Trajectory) -> bool:
        """Verify that ``traj`` connects ``initial_state`` to ``final_state`` with interior frames outside both."""
        if traj.positions is None or len(traj) < 3:
            raise ValueError("Initial trajectory must contain positions and at least 3 frames.")
        in_a = self.initial_state.contains(traj.positions)
        in_b = self.final_state.contains(traj.positions)
        ok = bool(in_a[0] and in_b[-1] and not np.any(in_a[1:-1]) and not np.any(in_b[1:-1]))
        if not ok:
            raise ValueError(
                "Initial trajectory does not satisfy the A -> B transition ensemble "
                f"(frame 0 in {self.initial_state.name}: {in_a[0]}, "
                f"frame -1 in {self.final_state.name}: {in_b[-1]}, "
                f"interior frames in A/B: {int(in_a[1:-1].sum())}/{int(in_b[1:-1].sum())}). "
                "Check your collective variable and state definitions."
            )
        return True

    def run(
        self,
        initial_trajectory: Trajectory,
        n_steps: int = 40,
        seed: Optional[int] = 42,
        progress: bool = True,
        shooting: str = "one-way",
    ) -> "TPSResult":
        """Run ``n_steps`` flexible-length shooting MC moves.

        The result also stores the initial path as step 0, so that ``result.n_moves == n_steps`` and
        ``result.n_steps == n_steps + 1`` (and ``accepted``, ``direction`` and ``md_frames`` have ``n_steps + 1`` entries).

        With ``shooting="one-way"`` only the part of the path before or after the shooting
        point is regenerated (using the stored velocities and the stochastic dynamics). With
        ``shooting="two-way"`` fresh Maxwell-Boltzmann velocities are drawn at the shooting
        point and the whole path is regenerated by integrating backward and forward in time
        (a trial path running from the final to the initial state is time-reversed).

        ``seed`` seeds the choice of the shooting points and the Langevin noise of the engine (see
        :meth:`OpenMMEngine.set_random_seed`), so that a run with the same seed is reproducible; with ``seed=None``
        the random numbers of the engine continue.
        """
        if shooting not in ("one-way", "two-way"):
            raise ValueError(f"Unknown shooting scheme {shooting!r}; expected 'one-way' or 'two-way'.")
        two_way = shooting == "two-way"
        self.verify_initial_trajectory(initial_trajectory)
        if initial_trajectory.velocities is None:
            raise ValueError("Initial trajectory must contain velocities.")
        if n_steps < 0:
            raise ValueError("n_steps cannot be negative.")
        # (one-way shooting combines the stored frames of positions, velocities and box vectors by index)
        if len(initial_trajectory.velocities) != len(initial_trajectory.positions):
            raise ValueError("The initial trajectory must have a velocity frame for every position frame.")
        if initial_trajectory.box_vectors is not None and len(initial_trajectory.box_vectors) != len(
            initial_trajectory.positions
        ):
            raise ValueError("The initial trajectory must have box vectors for every position frame.")
        if len(initial_trajectory.positions) > self.engine.n_frames_max:
            raise ValueError("The initial trajectory is longer than the maximum path length n_frames_max of the engine.")
        rng = np.random.default_rng(seed)
        self.engine.set_random_seed(seed)  # also the Langevin noise, so that a run with a given seed is reproducible

        # Store unique frames encountered in active trajectories (plus shooting points)
        cur_pos = initial_trajectory.positions.astype(np.float32).copy()
        cur_vel = initial_trajectory.velocities.astype(np.float32).copy()
        if initial_trajectory.box_vectors is not None:
            cur_box = initial_trajectory.box_vectors.astype(np.float32).copy()
        else:
            cur_box = np.zeros((len(cur_pos), 3, 3), dtype=np.float32)

        n0 = len(cur_pos)
        cur_ids = np.arange(n0, dtype=np.int32)
        next_frame_id = n0

        frame_phi = list(self.phi_cv(cur_pos).astype(np.float32))
        frame_psi = list(self.psi_cv(cur_pos).astype(np.float32))
        frame_pos_store = {i: cur_pos[i] for i in range(n0)}
        frame_box_store = {i: cur_box[i] for i in range(n0)}

        traj_offsets = [0, n0]
        all_frame_ids = list(cur_ids)
        accepted = [True]
        direction = [0]
        shooting_frame_ids = [-1]
        md_frames = [0]  # number of MD frames integrated in each trial move (accepted or not)

        iterator: Iterable[int] = range(1, n_steps + 1)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="TPS shooting moves")
            except ImportError:
                pass

        states = [self.initial_state, self.final_state]

        for _ in iterator:
            # Uniformly select an interior shooting frame (indices 1 .. L-2)
            L_old = len(cur_ids)
            k = int(rng.integers(1, L_old - 1))
            if two_way:
                shooting_frame_ids.append(int(cur_ids[k]))
                direction.append(2)
                is_accepted = False

                # New velocities at the shooting point, then integrate backward and forward in time.
                # The trial path is reactive if its two ends reach different states; if it runs from the
                # final to the initial state, it is time-reversed (v -> -v), which is equally probable.
                new_vel = self.engine.draw_velocities(cur_pos[k], cur_box[k], seed=int(rng.integers(1, 2**31 - 1)))
                # the whole trial path (backward segment, shooting frame, forward segment) is at most n_frames_max frames
                bwd_pos, bwd_vel, bwd_box, hit_bwd = self.engine.shoot_segment(
                    cur_pos[k], new_vel, cur_box[k], states=states, direction=-1,
                    max_frames=self.engine.n_frames_max - 1,
                )
                n_md = len(bwd_pos)
                if hit_bwd is not None:
                    fwd_pos, fwd_vel, fwd_box, hit_fwd = self.engine.shoot_segment(
                        cur_pos[k], new_vel, cur_box[k], states=states, direction=1,
                        max_frames=self.engine.n_frames_max - 1 - len(bwd_pos),
                    )
                    n_md += len(fwd_pos)
                    if hit_fwd is not None and hit_fwd is not hit_bwd:
                        if hit_bwd is self.final_state:
                            bwd_pos, bwd_vel, bwd_box, fwd_pos, fwd_vel, fwd_box = (
                                fwd_pos[::-1],
                                -fwd_vel[::-1],
                                fwd_box[::-1],
                                bwd_pos[::-1],
                                -bwd_vel[::-1],
                                bwd_box[::-1],
                            )
                            new_vel = -new_vel
                        L_new = len(bwd_pos) + 1 + len(fwd_pos)
                        if rng.random() < float(self.acceptance_fn(L_old, L_new)):
                            is_accepted = True
                            seg_pos = np.concatenate([bwd_pos, fwd_pos], axis=0)
                            seg_box = np.concatenate([bwd_box, fwd_box], axis=0)
                            m = len(seg_pos)
                            new_ids = np.arange(next_frame_id, next_frame_id + m, dtype=np.int32)
                            next_frame_id += m

                            frame_phi.extend(self.phi_cv(seg_pos).astype(np.float32).tolist())
                            frame_psi.extend(self.psi_cv(seg_pos).astype(np.float32).tolist())
                            for idx_local, fid in enumerate(new_ids):
                                frame_pos_store[int(fid)] = seg_pos[idx_local]
                                frame_box_store[int(fid)] = seg_box[idx_local]

                            # Only the shooting frame (with its new velocities) is shared with the old path
                            nb = len(bwd_pos)
                            cur_ids = np.concatenate([new_ids[:nb], cur_ids[k : k + 1], new_ids[nb:]])
                            cur_vel = np.concatenate([bwd_vel, new_vel[np.newaxis], fwd_vel], axis=0)
                            cur_pos = np.concatenate([bwd_pos, cur_pos[k : k + 1], fwd_pos], axis=0)
                            cur_box = np.concatenate([bwd_box, cur_box[k : k + 1], fwd_box], axis=0)

                accepted.append(is_accepted)
                md_frames.append(n_md)
                all_frame_ids.extend(cur_ids.tolist())
                traj_offsets.append(len(all_frame_ids))
                continue

            shot_dir = 1 if rng.random() < 0.5 else -1
            shooting_frame_ids.append(int(cur_ids[k]))
            direction.append(shot_dir)

            # the part of the old path that is kept (including the shooting frame) plus the new segment is at most n_frames_max frames
            n_kept = k + 1 if shot_dir == 1 else L_old - k
            seg_pos, seg_vel, seg_box, hit = self.engine.shoot_segment(
                cur_pos[k], cur_vel[k], cur_box[k], states=states, direction=shot_dir,
                max_frames=self.engine.n_frames_max - n_kept,
            )

            md_frames.append(len(seg_pos))
            expected_state = self.final_state if shot_dir == 1 else self.initial_state
            is_reactive = hit is expected_state
            is_accepted = False

            if is_reactive:
                if shot_dir == 1:
                    L_new = (k + 1) + len(seg_pos)
                else:
                    L_new = len(seg_pos) + (L_old - k)

                p_acc = float(self.acceptance_fn(L_old, L_new))
                if rng.random() < p_acc:
                    is_accepted = True
                    m = len(seg_pos)
                    new_ids = np.arange(next_frame_id, next_frame_id + m, dtype=np.int32)
                    next_frame_id += m

                    seg_phi = self.phi_cv(seg_pos).astype(np.float32)
                    seg_psi = self.psi_cv(seg_pos).astype(np.float32)
                    frame_phi.extend(seg_phi.tolist())
                    frame_psi.extend(seg_psi.tolist())
                    for idx_local, fid in enumerate(new_ids):
                        frame_pos_store[int(fid)] = seg_pos[idx_local]
                        frame_box_store[int(fid)] = seg_box[idx_local]

                    if shot_dir == 1:
                        cur_pos = np.concatenate([cur_pos[: k + 1], seg_pos], axis=0)
                        cur_vel = np.concatenate([cur_vel[: k + 1], seg_vel], axis=0)
                        cur_box = np.concatenate([cur_box[: k + 1], seg_box], axis=0)
                        cur_ids = np.concatenate([cur_ids[: k + 1], new_ids])
                    else:
                        cur_pos = np.concatenate([seg_pos, cur_pos[k:]], axis=0)
                        cur_vel = np.concatenate([seg_vel, cur_vel[k:]], axis=0)
                        cur_box = np.concatenate([seg_box, cur_box[k:]], axis=0)
                        cur_ids = np.concatenate([new_ids, cur_ids[k:]])

            accepted.append(is_accepted)
            all_frame_ids.extend(cur_ids.tolist())
            traj_offsets.append(len(all_frame_ids))

        n_frames = len(frame_phi)
        positions_arr = np.stack([frame_pos_store[i] for i in range(n_frames)], axis=0)
        box_arr = np.stack([frame_box_store[i] for i in range(n_frames)], axis=0)

        return TPSResult(
            frame_ids=np.asarray(all_frame_ids, dtype=np.int32),
            traj_offsets=np.asarray(traj_offsets, dtype=np.int32),
            phi=np.asarray(frame_phi, dtype=np.float32),
            psi=np.asarray(frame_psi, dtype=np.float32),
            accepted=np.asarray(accepted, dtype=bool),
            direction=np.asarray(direction, dtype=np.int8),
            timestep_ps=self.engine.snapshot_timestep_ps,
            shooting_frame_ids=np.asarray(shooting_frame_ids, dtype=np.int32),
            positions=positions_arr,
            box_vectors=box_arr,
            pdb_file=self.engine.pdb_file,
            md_frames=np.asarray(md_frames, dtype=np.int32),
        )


@dataclass
class TPSResult:
    """Result container for both short (coordinate-bearing) and long (CV-only) TPS runs."""

    frame_ids: np.ndarray
    traj_offsets: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    accepted: np.ndarray
    direction: np.ndarray  # 0 = initial, +1 = forward, -1 = backward, 2 = two-way
    timestep_ps: float = 0.02
    shooting_frame_ids: Optional[np.ndarray] = None
    positions: Optional[np.ndarray] = None
    box_vectors: Optional[np.ndarray] = None
    pdb_file: Optional[str] = None
    # MD frames integrated per step: entry 0 is the initial path (0 frames), entries 1..n_moves are the trial moves
    md_frames: Optional[np.ndarray] = None

    @property
    def n_steps(self) -> int:
        """Number of stored steps: the initial path (step 0) plus the trial moves, so ``n_moves + 1``."""
        return len(self.accepted)

    @property
    def n_moves(self) -> int:
        """Number of trial moves (the ``n_steps`` argument of ``FlexibleTPS.run``); the initial path is not counted."""
        return len(self.accepted) - 1

    def save(self, path: Union[str, Path]) -> None:
        payload = dict(
            frame_ids=self.frame_ids,
            traj_offsets=self.traj_offsets,
            phi=self.phi,
            psi=self.psi,
            accepted=self.accepted,
            direction=self.direction,
            timestep_ps=np.float64(self.timestep_ps),
        )
        if self.shooting_frame_ids is not None:
            payload["shooting_frame_ids"] = self.shooting_frame_ids
        if self.positions is not None:
            payload["positions"] = self.positions
        if self.box_vectors is not None:
            payload["box_vectors"] = self.box_vectors
        if self.md_frames is not None:
            payload["md_frames"] = self.md_frames
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Union[str, Path], pdb_file: Optional[Union[str, Path]] = None) -> "TPSResult":
        data = np.load(path)
        return cls(
            frame_ids=data["frame_ids"],
            traj_offsets=data["traj_offsets"],
            phi=data["phi"],
            psi=data["psi"],
            accepted=data["accepted"],
            direction=data["direction"],
            timestep_ps=float(data["timestep_ps"]) if "timestep_ps" in data else 0.02,
            shooting_frame_ids=data["shooting_frame_ids"] if "shooting_frame_ids" in data else None,
            positions=data["positions"] if "positions" in data else None,
            box_vectors=data["box_vectors"] if "box_vectors" in data else None,
            pdb_file=str(pdb_file) if pdb_file is not None else None,
            md_frames=data["md_frames"] if "md_frames" in data else None,
        )

    def active_frame_ids(self, step: int) -> np.ndarray:
        # a negative step counts from the end, as for a list (without this, step = -1 would give an empty path)
        n_paths = len(self.traj_offsets) - 1
        if step < 0:
            step += n_paths
        if not 0 <= step < n_paths:
            raise IndexError(f"step is out of range: there are {n_paths} paths (steps 0 to {n_paths - 1}).")
        return self.frame_ids[self.traj_offsets[step] : self.traj_offsets[step + 1]]

    def trajectory(self, step: int) -> Trajectory:
        fids = self.active_frame_ids(step)
        pos = self.positions[fids] if self.positions is not None else None
        box = self.box_vectors[fids] if self.box_vectors is not None else None
        return Trajectory(
            frame_ids=fids,
            phi=self.phi[fids],
            psi=self.psi[fids],
            positions=pos,
            box_vectors=box,
            pdb_file=self.pdb_file,
            timestep_ps=self.timestep_ps,
        )

    def shooting_point(self, step: int) -> Trajectory:
        """Return the single-frame shooting snapshot for MC step ``step`` (>= 1)."""
        if (
            self.shooting_frame_ids is None
            or not 1 <= step < len(self.shooting_frame_ids)
            or self.shooting_frame_ids[step] < 0
        ):
            raise ValueError("Shooting snapshot index is not available for this step/dataset.")
        fid = int(self.shooting_frame_ids[step])
        fids = np.array([fid], dtype=np.int32)
        pos = self.positions[fids] if self.positions is not None else None
        box = self.box_vectors[fids] if self.box_vectors is not None else None
        return Trajectory(
            frame_ids=fids,
            phi=self.phi[fids],
            psi=self.psi[fids],
            positions=pos,
            box_vectors=box,
            pdb_file=self.pdb_file,
            timestep_ps=self.timestep_ps,
        )

    def path_lengths(self) -> np.ndarray:
        """Return array of active trajectory lengths (in frames) across all stored steps."""
        return np.diff(self.traj_offsets)

    def move_summary(self) -> dict:
        """Print and return acceptance statistics for all shooting moves."""
        acc = self.accepted[1:]
        dirs = self.direction[1:]
        n_total = len(acc)
        n_acc = int(acc.sum())
        n_fwd = int((dirs == 1).sum())
        n_fwd_acc = int((acc & (dirs == 1)).sum())
        n_bwd = int((dirs == -1).sum())
        n_bwd_acc = int((acc & (dirs == -1)).sum())
        if n_total > 0 and np.all(dirs == 2):
            print(f"Two-way shooting: {n_acc}/{n_total} accepted ({100.0 * n_acc / n_total:.2f}%)")
            return {"total": n_total, "accepted": n_acc}
        print(
            f"One-way shooting: {n_acc}/{n_total} accepted ({100.0 * n_acc / max(1, n_total):.2f}%)\n"
            f"  Forward shots : {n_fwd_acc}/{n_fwd} ({100.0 * n_fwd_acc / max(1, n_fwd):.2f}%)\n"
            f"  Backward shots: {n_bwd_acc}/{n_bwd} ({100.0 * n_bwd_acc / max(1, n_bwd):.2f}%)"
        )
        return {
            "total": n_total,
            "accepted": n_acc,
            "forward_total": n_fwd,
            "forward_accepted": n_fwd_acc,
            "backward_total": n_bwd,
            "backward_accepted": n_bwd_acc,
        }

    def decorrelated_steps(self, max_steps: Optional[int] = None) -> List[int]:
        """Return step indices of decorrelated trajectories (including step 0).

        A path is decorrelated once it shares zero frames with the previous decorrelated path.
        """
        stop = self.n_steps if max_steps is None else min(self.n_steps, max_steps + 1)
        decorr = [0]
        prev_set = set(self.active_frame_ids(0).tolist())
        for s in range(1, stop):
            if self.accepted[s]:
                cur_set = set(self.active_frame_ids(s).tolist())
                if prev_set.isdisjoint(cur_set):
                    decorr.append(s)
                    prev_set = cur_set
        return decorr

    def plot_path_tree(self, max_steps: int = 40, ax=None):
        """Plot the replica history (path) tree for the first ``max_steps`` moves.

        Each row corresponds to an accepted path (plus step 0); blue segments are newly
        generated backward shots, red segments are newly generated forward shots, the
        first decorrelated path is highlighted in green, and decorrelated paths are
        marked along the left margin. A two-way shot regenerates both the backward (blue)
        and the forward (red) part; only the shooting frame in between is kept. A thin vertical
        line connects every path with the previous accepted path at the shooting point.
        """
        stop = min(self.n_steps, max_steps + 1)
        decorr = set(self.decorrelated_steps(max_steps=max_steps))
        first_decorr = sorted(decorr)[1] if len(decorr) > 1 else None

        # the last entry is the aligned frame index of the shooting point (None for the initial path)
        rows = []  # (step, [(x_start, seg_len, color), ...], is_decorr, full_x0, full_len, shooting_x)
        prev = self.active_frame_ids(0)
        x_offset = 0
        rows.append((0, [(0, len(prev), "black")], True, 0, len(prev), None))

        for s in range(1, stop):
            if not self.accepted[s]:
                continue
            cur = self.active_frame_ids(s)
            d = int(self.direction[s])
            if d == 2:
                # two-way shot: align on the shooting frame, the only frame shared with the previous path
                if self.shooting_frame_ids is None:
                    raise ValueError("plot_path_tree: the shooting frames of the two-way shots were not stored.")
                fid = int(self.shooting_frame_ids[s])
                k_prev = int(np.nonzero(prev == fid)[0][0])
                k_cur = int(np.nonzero(cur == fid)[0][0])
                x_offset = x_offset + k_prev - k_cur
                segments = [
                    (x_offset, k_cur, "tab:blue"),
                    (x_offset + k_cur + 1, len(cur) - k_cur - 1, "tab:red"),
                ]
                rows.append((s, segments, s in decorr, x_offset, len(cur), x_offset + k_cur))
                prev = cur
                continue
            if d == 1:
                # common prefix
                m = min(len(prev), len(cur))
                k = 0
                while k < m and prev[k] == cur[k]:
                    k += 1
                seg_start = x_offset + k
                seg_len = len(cur) - k
                color = "tab:red"
                # the last frame of the old path that is kept
                shooting_x = seg_start - 1
            else:
                # common suffix
                m = min(len(prev), len(cur))
                k = 0
                while k < m and prev[-1 - k] == cur[-1 - k]:
                    k += 1
                new_len = len(cur) - k
                x_offset = x_offset + (len(prev) - k) - new_len
                seg_start = x_offset
                seg_len = new_len
                color = "tab:blue"
                # the first frame of the old path that is kept
                shooting_x = seg_start + seg_len

            rows.append((s, [(seg_start, seg_len, color)], s in decorr, x_offset, len(cur), shooting_x))
            prev = cur

        if ax is None:
            height = max(3.5, 0.25 * len(rows) + 1.2)
            _, ax = plt.subplots(figsize=(9, height))

        # Shift all x coordinates so leftmost frame is at 0
        min_x = min(r[3] for r in rows)
        max_x = max(r[3] + r[4] for r in rows)

        for y_idx, (step, segments, is_dec, full_x0, full_len, shooting_x) in enumerate(rows):
            if step == first_decorr:
                ax.axhspan(y_idx - 0.45, y_idx + 0.45, color="lightgreen", alpha=0.5, zorder=0)
            # Faint full path extent, bold newly generated segment
            ax.barh(y_idx, full_len, left=full_x0 - min_x, height=0.35, color="lightgray", alpha=0.45, zorder=1)
            for seg_start, seg_len, color in segments:
                ax.barh(y_idx, max(seg_len, 0.6), left=seg_start - min_x, height=0.65, color=color, zorder=2)
            # the shooting point: a vertical line from the previous accepted path (the row above) to this path
            if shooting_x is not None:
                x = shooting_x - min_x + 0.5
                ax.plot([x, x], [y_idx - 1, y_idx], color="black", lw=1.0, zorder=3)
            if is_dec and step > 0:
                ax.plot(-0.02 * (max_x - min_x), y_idx, marker="s", color="darkgreen", markersize=5, clip_on=False)

        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([str(r[0]) for r in rows], fontsize=9)
        ax.tick_params(axis="x", labelsize=10)
        ax.invert_yaxis()
        # explicit font sizes: the long title must fit, also with the larger fonts of the molsim style
        ax.set_xlabel("Aligned frame index", fontsize=12)
        ax.set_ylabel("Accepted MC step", fontsize=12)
        ax.set_title(
            "Path tree (blue: backward, red: forward, line: shooting point, green: first decorrelated)",
            fontsize=11,
            fontweight="normal",
        )
        ax.grid(False)
        ax.grid(axis="x", alpha=0.3)
        return ax

    def path_density(
        self,
        bin_width_deg: float = 2.0,
        phi_range: Tuple[float, float] = (-np.pi, np.pi),
        psi_range: Tuple[float, float] = (-np.pi, np.pi),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the 2D path density histogram: fraction of active paths visiting each (phi, psi) bin.

        Consecutive trajectory frames are connected along shortest periodic segments so that paths
        do not skip intermediate bins when frame spacing exceeds ``bin_width_deg``.
        """
        bw = np.deg2rad(bin_width_deg)
        n_phi = max(1, int(round((phi_range[1] - phi_range[0]) / bw)))
        n_psi = max(1, int(round((psi_range[1] - psi_range[0]) / bw)))
        phi_edges = np.linspace(phi_range[0], phi_range[1], n_phi + 1)
        psi_edges = np.linspace(psi_range[0], psi_range[1], n_psi + 1)
        bw_phi = (phi_range[1] - phi_range[0]) / n_phi
        bw_psi = (psi_range[1] - psi_range[0]) / n_psi

        counts = np.zeros((n_phi, n_psi), dtype=np.int32)
        flat_counts = counts.ravel()

        last_visited = np.empty(0, dtype=np.int32)
        for s in range(self.n_steps):
            if s > 0 and not self.accepted[s]:
                flat_counts[last_visited] += 1
                continue
            fids = self.active_frame_ids(s)
            if len(fids) == 0:
                last_visited = np.empty(0, dtype=np.int32)
                continue
            p = self.phi[fids]
            q = self.psi[fids]
            if len(fids) == 1:
                ps, qs = p, q
            else:
                p0, p1 = p[:-1], p[1:]
                q0, q1 = q[:-1], q[1:]
                dp = (p1 - p0 + np.pi) % (2.0 * np.pi) - np.pi
                dq = (q1 - q0 + np.pi) % (2.0 * np.pi) - np.pi
                n_seg = np.maximum(
                    1,
                    np.ceil(np.maximum(np.abs(dp) / bw_phi, np.abs(dq) / bw_psi) * 2.0).astype(np.int32),
                )
                total = int(n_seg.sum())
                seg_idx = np.repeat(np.arange(len(n_seg)), n_seg)
                starts = np.cumsum(n_seg) - n_seg
                t = (np.arange(total) - np.repeat(starts, n_seg)) / np.repeat(n_seg, n_seg)
                ps = np.empty(total + 1, dtype=np.float64)
                qs = np.empty(total + 1, dtype=np.float64)
                ps[:-1] = p0[seg_idx] + t * dp[seg_idx]
                qs[:-1] = q0[seg_idx] + t * dq[seg_idx]
                ps[-1] = p[-1]
                qs[-1] = q[-1]

            # periodic images: wrapped into the 2 pi window that starts at the lower edge of the range
            ps = (ps - phi_range[0]) % (2.0 * np.pi) + phi_range[0]
            qs = (qs - psi_range[0]) % (2.0 * np.pi) + psi_range[0]
            in_range = (
                (ps >= phi_range[0])
                & (ps <= phi_range[1])
                & (qs >= psi_range[0])
                & (qs <= psi_range[1])
            )
            if np.any(in_range):
                phi_idx = np.minimum(np.floor((ps[in_range] - phi_range[0]) / bw_phi).astype(np.int32), n_phi - 1)
                psi_idx = np.minimum(np.floor((qs[in_range] - psi_range[0]) / bw_psi).astype(np.int32), n_psi - 1)
                last_visited = np.unique(phi_idx * n_psi + psi_idx)
                flat_counts[last_visited] += 1
            else:
                last_visited = np.empty(0, dtype=np.int32)

        density = counts.astype(np.float64) / float(self.n_steps)
        return density, phi_edges, psi_edges

    def plot_path_density(
        self,
        density: Optional[np.ndarray] = None,
        phi_edges: Optional[np.ndarray] = None,
        psi_edges: Optional[np.ndarray] = None,
        xlim: Tuple[float, float] = (-np.pi, np.pi),
        ylim: Tuple[float, float] = (-np.pi, np.pi),
        cmap: str = "Blues",
        ax=None,
    ):
        """Plot a 2D path density histogram in ``(phi, psi)``."""
        if density is None or phi_edges is None or psi_edges is None:
            density, phi_edges, psi_edges = self.path_density()
        if ax is None:
            _, ax = plt.subplots()
        mesh = ax.pcolormesh(phi_edges, psi_edges, density.T, cmap=cmap, shading="flat")
        plt.colorbar(mesh, ax=ax, label="Fraction of paths")
        ticks = np.arange(-np.pi, np.pi + 0.01, np.pi / 4)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([f"{t:.2f}" for t in ticks], fontsize=10)
        ax.set_yticklabels([f"{t:.2f}" for t in ticks], fontsize=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$\phi$ / rad")
        ax.set_ylabel(r"$\psi$ / rad")
        return ax


# ---------------------------------------------------------------------------
# Committor analysis container
# ---------------------------------------------------------------------------


@dataclass
class CommittorResult:
    """Committor shots of a set of snapshots, with a table of collective variables for every snapshot.

    ``count_A`` and ``count_B`` are the number of shots of every snapshot that ended in the
    initial state A and in the final state B.
    """

    names: List[str]  # names of the collective variables
    values: np.ndarray  # (n_snapshots, n_cvs)
    count_A: np.ndarray
    count_B: np.ndarray
    state_A: str = "A"
    state_B: str = "B"
    isocommittor_indices: Optional[np.ndarray] = None
    isocommittor_positions: Optional[np.ndarray] = None
    isocommittor_box_vectors: Optional[np.ndarray] = None
    pdb_file: Optional[str] = None

    @property
    def n_snapshots(self) -> int:
        return len(self.values)

    @property
    def n_shots(self) -> int:
        """Number of shots per snapshot."""
        return int((self.count_A + self.count_B).max()) if self.n_snapshots > 0 else 0

    @property
    def n_shots_total(self) -> int:
        return int((self.count_A + self.count_B).sum())

    @property
    def p_B(self) -> np.ndarray:
        """Estimated committor probability p_B (fraction ending in the final state B) for each snapshot."""
        total = self.count_A + self.count_B
        return self.count_B.astype(np.float64) / np.maximum(total, 1)

    def cv(self, *names: str) -> np.ndarray:
        """Return the values of one collective variable (1D) or of several (2D, one column per name)."""
        cols = [self.names.index(name) for name in names]
        return self.values[:, cols[0]] if len(cols) == 1 else self.values[:, cols]

    @property
    def phi(self) -> np.ndarray:
        return self.cv("phi")

    @property
    def psi(self) -> np.ndarray:
        return self.cv("psi")

    @classmethod
    def load(cls, path: Union[str, Path], pdb_file: Optional[Union[str, Path]] = None) -> "CommittorResult":
        data = np.load(path)
        return cls(
            names=[str(name) for name in data["names"]],
            values=data["values"],
            count_A=data["count_A"],
            count_B=data["count_B"],
            state_A=str(data["state_A"]) if "state_A" in data else "A",
            state_B=str(data["state_B"]) if "state_B" in data else "B",
            isocommittor_indices=data["isocommittor_indices"] if "isocommittor_indices" in data else None,
            isocommittor_positions=data["isocommittor_positions"] if "isocommittor_positions" in data else None,
            isocommittor_box_vectors=data["isocommittor_box_vectors"] if "isocommittor_box_vectors" in data else None,
            pdb_file=str(pdb_file) if pdb_file is not None else None,
        )

    def to_pandas(self, label: Optional[str] = None):
        """Return a ``pandas.DataFrame`` of shot counts per state and committor ``p_B``.

        If ``label`` is the name of a collective variable, the table is indexed by its values.
        """
        import pandas as pd

        df = pd.DataFrame({self.state_A: self.count_A, self.state_B: self.count_B, "p_B": self.p_B})
        if label is not None:
            df.index = pd.Index(self.cv(label), name=label)
        return df

    def committor_histogram_1d(
        self, cv_values: np.ndarray, bins: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute 1D committor histogram: total shots reaching state B divided by total shots in each bin."""
        cv_values = np.asarray(cv_values, dtype=np.float64)
        total_shots = self.count_A + self.count_B
        num, edges = np.histogram(cv_values, bins=bins, weights=self.count_B)
        den, _ = np.histogram(cv_values, bins=edges, weights=total_shots)
        with np.errstate(divide="ignore", invalid="ignore"):
            hist = np.where(den > 0, num / den, np.nan)
        return hist, edges

    def committor_histogram_2d(
        self, x: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None, bins: int = 20
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute 2D committor histogram p_B(x, y); by default p_B(phi, psi)."""
        x = self.phi if x is None else np.asarray(x, dtype=np.float64)
        y = self.psi if y is None else np.asarray(y, dtype=np.float64)
        total_shots = self.count_A + self.count_B
        num, xedges, yedges = np.histogram2d(x, y, bins=bins, weights=self.count_B)
        den, _, _ = np.histogram2d(x, y, bins=[xedges, yedges], weights=total_shots)
        with np.errstate(divide="ignore", invalid="ignore"):
            hist = np.where(den > 0, num / den, np.nan)
        return hist, xedges, yedges

    def isocommittor_view(
        self, index: int, pdb_file: Optional[Union[str, Path]] = None, width: int = 640, height: int = 420
    ):
        """Return a ``pyiraspa`` viewer of the ``index``-th 50% isocommittor snapshot."""
        if self.isocommittor_positions is None:
            raise ValueError("This committor dataset does not store isocommittor coordinates.")
        pdb = pdb_file or self.pdb_file
        if pdb is None:
            raise ValueError("A pdb_file must be provided for the elements and the names of the atoms.")
        return _molecule_view(self.isocommittor_positions[index], pdb, width, height)


# ---------------------------------------------------------------------------
# Reaction-coordinate optimisation by likelihood maximisation
# ---------------------------------------------------------------------------


def committor_log_likelihood(r: np.ndarray, count_A: np.ndarray, count_B: np.ndarray) -> float:
    """Log-likelihood of the committor shots for the model ``p_B = 1 / (1 + exp(-r))``.

    Every shot from snapshot ``k`` is an independent trial that ends in the final state B with
    probability ``p_B(r_k)`` and in the initial state A with probability ``1 - p_B(r_k)``.
    """
    r = np.asarray(r, dtype=np.float64)
    return float(-np.sum(count_B * np.logaddexp(0.0, -r) + count_A * np.logaddexp(0.0, r)))


@dataclass
class ReactionCoordinateFit:
    """Result of :func:`fit_reaction_coordinate`."""

    intercept: float
    weights: np.ndarray  # weights of the standardised collective variables
    log_likelihood: float
    r: np.ndarray  # reaction coordinate value of every snapshot
    p_B: np.ndarray  # model committor of every snapshot


def _sigmoid(r: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-r)), without an overflow warning for a large negative r (the result is then 0)."""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-r))


def fit_reaction_coordinate(
    cvs: np.ndarray,
    count_A: np.ndarray,
    count_B: np.ndarray,
    log_likelihood: Callable[[np.ndarray, np.ndarray, np.ndarray], float] = committor_log_likelihood,
) -> ReactionCoordinateFit:
    """Fit a linear reaction coordinate to committor shots by likelihood maximisation.

    The trial reaction coordinate is ``r = w_0 + sum_i w_i * (q_i - mean(q_i)) / std(q_i)`` and the
    committor is modelled as ``p_B = 1 / (1 + exp(-r))`` (Peters and Trout, J. Chem. Phys. 125, 054108 (2006)).

    Parameters
    ----------
    cvs : np.ndarray
        Collective variable values, shape ``(n_snapshots,)`` or ``(n_snapshots, n_cvs)``.
    count_A, count_B : np.ndarray
        Number of shots of every snapshot that ended in the initial and in the final state.
    log_likelihood : callable
        Function ``log_likelihood(r, count_A, count_B)`` that returns the log-likelihood.
    """
    from scipy.optimize import minimize

    q = np.asarray(cvs, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, np.newaxis]
    spread = q.std(axis=0)
    if np.any(spread == 0.0):
        raise ValueError(
            "fit_reaction_coordinate: collective variable(s) "
            f"{np.flatnonzero(spread == 0.0).tolist()} have the same value in all snapshots and cannot be used."
        )
    z = (q - q.mean(axis=0)) / spread
    design = np.column_stack([np.ones(len(z)), z])
    count_A = np.asarray(count_A, dtype=np.float64)
    count_B = np.asarray(count_B, dtype=np.float64)

    def objective(w: np.ndarray) -> float:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = log_likelihood(design @ w, count_A, count_B)
        return -float(value) if np.isfinite(value) else 1e300

    res = minimize(objective, np.zeros(design.shape[1]), method="BFGS")
    r = design @ res.x
    return ReactionCoordinateFit(
        intercept=float(res.x[0]),
        weights=res.x[1:].copy(),
        log_likelihood=-float(res.fun),
        r=r,
        p_B=_sigmoid(r),
    )


# ---------------------------------------------------------------------------
# Transition interface sampling (TIS) with replica exchange
# ---------------------------------------------------------------------------


def measure_flux(
    engine: OpenMMEngine,
    state_A: PeriodicState,
    state_B: PeriodicState,
    position: np.ndarray,
    n_frames: int,
    seed: Optional[int] = None,
    box_vectors: Optional[np.ndarray] = None,
) -> Tuple[int, float]:
    """Count how often an MD trajectory leaves state A, for the flux factor of the TIS rate constant.

    The trajectory is started from ``position`` (a configuration in A) with Maxwell-Boltzmann velocities
    and is run for ``n_frames`` frames. An exit is counted every time a frame in A is followed by a frame
    in the region between the states. Returns ``(n_exits, time_ps)``, where ``time_ps`` is the time during
    which A was the most recently visited state.
    """
    import openmm.unit as unit

    if not state_A.contains(np.asarray(position)[None])[0]:
        raise ValueError("measure_flux: the initial position must be in state A.")
    if n_frames < 0:
        raise ValueError("measure_flux: n_frames cannot be negative.")
    engine.set_random_seed(seed)  # also the Langevin noise, so that a run with a given seed is reproducible
    velocity = engine.draw_velocities(position, box_vectors, seed=seed)
    engine.context.setVelocities(np.asarray(velocity, dtype=np.float64) * (unit.nanometer / unit.picosecond))
    in_A_before = True
    last_state_is_A = True
    n_exits = 0
    frames_A = 0
    for _ in range(int(n_frames)):
        engine.integrator.step(engine.n_steps_per_frame)
        p = engine.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        in_A = state_A.contains(p)
        in_B = (not in_A) and state_B.contains(p)
        if in_A:
            last_state_is_A = True
        elif in_B:
            last_state_is_A = False
        elif in_A_before:
            n_exits += 1
        if last_state_is_A:
            frames_A += 1
        in_A_before = in_A
    return n_exits, frames_A * engine.snapshot_timestep_ps


@dataclass
class TISResult:
    """Paths sampled in one interface ensemble of a TIS simulation (one entry per cycle).

    The paths of the ensemble of interface ``interface`` start in state A, cross the interface, and
    end in A or in B. ``lambda_max`` is the largest value of the order parameter that a path reaches;
    it is infinite for a path that ends in B, which by definition crosses all interfaces.
    """

    interface: float
    lambda_max: np.ndarray
    reached_B: np.ndarray
    lengths: np.ndarray  # path lengths in frames
    accepted: np.ndarray  # whether the shooting or time-reversal move of the cycle was accepted
    swapped: np.ndarray  # whether the path was exchanged with that of a neighbouring ensemble in the cycle
    md_frames: np.ndarray  # MD frames integrated in the cycle
    recorded_cv: Optional[np.ndarray] = None  # value of the recorded CV where the path first reaches `record_at`
    timestep_ps: float = 0.02
    flux_per_ps: Optional[float] = None  # exits from A per unit of time during which A was the most recently visited state (same for all ensembles)

    @property
    def n_cycles(self) -> int:
        return len(self.lambda_max)

    def crossing_probability(self, lambda_values: np.ndarray) -> np.ndarray:
        """Fraction of the paths that reach each of ``lambda_values`` (paths that end in B reach all values)."""
        return np.array([(self.lambda_max >= value).mean() for value in np.atleast_1d(lambda_values)])


def save_tis_results(path: Union[str, Path], results: Sequence[TISResult]) -> None:
    """Save the interface ensembles of a TIS simulation in one ``.npz`` file."""
    payload = dict(interfaces=np.array([r.interface for r in results]), timestep_ps=np.float64(results[0].timestep_ps))
    if results[0].flux_per_ps is not None:
        payload["flux_per_ps"] = np.float64(results[0].flux_per_ps)
    for i, r in enumerate(results):
        payload[f"lambda_max_{i}"] = r.lambda_max.astype(np.float64)  # compared with the (float64) interfaces
        payload[f"reached_B_{i}"] = r.reached_B
        payload[f"lengths_{i}"] = r.lengths.astype(np.int32)
        payload[f"accepted_{i}"] = r.accepted
        payload[f"swapped_{i}"] = r.swapped
        payload[f"md_frames_{i}"] = r.md_frames.astype(np.int32)
        if r.recorded_cv is not None:
            payload[f"recorded_cv_{i}"] = r.recorded_cv.astype(np.float32)
    np.savez_compressed(path, **payload)


def load_tis_results(path: Union[str, Path]) -> List[TISResult]:
    """Load the interface ensembles saved by :func:`save_tis_results`."""
    data = np.load(path)

    def lambda_max(i: int, interface: float) -> np.ndarray:
        values = data[f"lambda_max_{i}"]
        if values.dtype == np.float32:
            # older files store lambda_max in single precision: a path that just crosses the interface can then be
            # rounded to a value just below it. Such values (within the float32 rounding) are put on the interface,
            # so that, e.g., the crossing probability of ensemble i >= 1 at its own interface is exactly 1.
            values = values.astype(np.float64)
            tolerance = 2.0 * float(np.spacing(np.float32(abs(interface))))
            values[(values < interface) & (values >= interface - tolerance)] = interface
        return values.astype(np.float64)

    return [
        TISResult(
            interface=float(value),
            lambda_max=lambda_max(i, float(value)),
            reached_B=data[f"reached_B_{i}"],
            lengths=data[f"lengths_{i}"],
            accepted=data[f"accepted_{i}"],
            swapped=data[f"swapped_{i}"],
            md_frames=data[f"md_frames_{i}"],
            recorded_cv=data[f"recorded_cv_{i}"] if f"recorded_cv_{i}" in data else None,
            timestep_ps=float(data["timestep_ps"]),
            flux_per_ps=float(data["flux_per_ps"]) if "flux_per_ps" in data else None,
        )
        for i, value in enumerate(data["interfaces"])
    ]


class InterfaceSampler:
    """Transition interface sampling with flexible-length one-way shooting and replica exchange.

    Every interface ``lambda_i`` has its own path ensemble: paths that start in state A, cross
    ``lambda_i`` and end in A or in B. The first interface is the boundary of A, so that its ensemble
    consists of all excursions out of A. These are generated by plain MD inside A: in every cycle the MD
    trajectory is continued until it leaves A again, which gives a new, independent path of the first
    ensemble (and the flux out of A). The other ensembles perform a shooting move (or, with probability
    ``reversal_probability``, a time-reversal move for paths that return to A). After that, paths are
    exchanged between neighbouring ensembles (a path of ensemble ``i`` can be moved to ensemble ``i + 1``
    if it also crosses ``lambda_(i+1)``). In this way the ensembles are continuously supplied with paths
    that leave A at representative configurations.

    The states and the order parameter can be defined with different collective variables. A path that
    ends in B counts as a path that crosses all interfaces, so that every ensemble contains the paths of
    the next one.

    Limitations (approximations of this simple scheme):

    * Passing the MD excursions to the second ensemble is not an exact Monte Carlo move, unlike the minus
      move of replica exchange TIS (van Erp, Phys. Rev. Lett. 98, 268301 (2007)). The MD trajectory that
      generates the next excursions continues from the end of the excursion that was passed on, so that
      how long a path stays in the second ensemble can be correlated with the path itself. If the MD in A
      has slow degrees of freedom that persist over many excursions, this biases the second and higher
      ensembles. For vacuum alanine dipeptide the excursions decorrelate within one or two exits, and the
      crossing probabilities of the second and third ensemble agree with the fractions computed directly
      from the MD excursions within the statistical error (3 to 4 %).
    * The first ensemble contains all MD excursions out of ``state_A``; it is not checked that they cross
      ``interfaces[0]``. The first interface should therefore coincide with the boundary of A (as in the
      tutorial): with a first interface further away, the flux and the first crossing probability would still
      be those of the boundary of A.
    * When the MD in A reaches B (directly from A, or at the end of an excursion), the MD is continued
      from the last frame in A with new Maxwell-Boltzmann velocities instead of following the molecule
      in B. Such restarts are rare (none in 6 ns at 300 K; 0.3 % of the exits at 500 K, all of them
      direct jumps over the boundary at 120 degrees, which is not one of the interfaces).
    """

    def __init__(
        self,
        engine: OpenMMEngine,
        state_A: PeriodicState,
        state_B: PeriodicState,
        order_parameter: Callable[[np.ndarray], np.ndarray],
        interfaces: Sequence[float],
        reversal_probability: float = 0.2,
        record_cv: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        record_at: float = 0.0,
    ):
        self.engine = engine
        self.state_A = state_A
        self.state_B = state_B
        self.order_parameter = order_parameter
        self.interfaces = [float(value) for value in interfaces]
        if len(self.interfaces) == 0 or np.any(np.diff(self.interfaces) <= 0.0):
            raise ValueError("interfaces must be a non-empty, strictly increasing list of order parameter values.")
        self.reversal_probability = float(reversal_probability)
        self.record_cv = record_cv
        self.record_at = float(record_at)

    def _describe(self, pos: np.ndarray) -> Tuple[float, bool]:
        """Return the largest order parameter value of a path (infinite if it ends in B) and whether it ends in B."""
        # (state A has precedence on a boundary that the states share, as in the generation of the paths)
        reached_B = bool(self.state_B.contains(pos[-1])) and not bool(self.state_A.contains(pos[-1]))
        if reached_B:
            return np.inf, True
        interior = np.asarray(self.order_parameter(pos))[1:-1]
        return (float(interior.max()) if len(interior) else -np.inf), False

    def _record(self, pos: np.ndarray) -> float:
        if self.record_cv is None:
            return np.nan
        # as in _describe: the last frame of a path that returns to A is not part of the excursion (with a periodic
        # order parameter it can lie across the branch cut, at a large value of lambda inside A)
        reached_B = bool(self.state_B.contains(pos[-1])) and not bool(self.state_A.contains(pos[-1]))
        lam = np.asarray(self.order_parameter(pos))[1:] if reached_B else np.asarray(self.order_parameter(pos))[1:-1]
        reached = np.nonzero(lam >= self.record_at)[0]
        if len(reached) == 0:
            return np.nan
        return float(self.record_cv(pos[1 + reached[0]][np.newaxis])[0])

    def _next_excursion(self, md_state: dict, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, int]:
        """Continue the MD trajectory inside A until it leaves A, and follow the excursion until A or B is reached.

        Returns the excursion (positions and velocities, starting with the last frame in A) and the number
        of MD frames. ``md_state`` (the current frame of the MD trajectory and the number of frames) is updated.
        """
        import openmm.unit as unit

        ctx = self.engine.context
        # The periodic box of the path (None in vacuum): without this, the first cycle would use the box of the PDB file
        box = md_state.get("box")
        self.engine._set_box_vectors(box)
        velocity_unit = unit.nanometer / unit.picosecond
        n_frames = 0
        # This is plain MD, not a Monte Carlo move: the excursion is not limited to n_frames_max frames. (An
        # excursion that is longer is not swapped to the next ensemble, see run: the paths of the ensembles i >= 1
        # have at most n_frames_max frames.)
        while True:
            ctx.setPositions(np.asarray(md_state["pos"], dtype=np.float64) * unit.nanometer)
            ctx.setVelocities(np.asarray(md_state["vel"], dtype=np.float64) * velocity_unit)
            pos, vel = [md_state["pos"]], [md_state["vel"]]
            left_A = False
            while True:
                self.engine.integrator.step(self.engine.n_steps_per_frame)
                st = ctx.getState(getPositions=True, getVelocities=True)
                p = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float32)
                v = st.getVelocities(asNumpy=True).value_in_unit(velocity_unit).astype(np.float32)
                n_frames += 1
                md_state["frames_in_A"] += 1  # time during which A is the most recently visited state
                in_A = self.state_A.contains(p)
                if not left_A:
                    if in_A:
                        pos, vel = [p], [v]  # still in A: this is the new candidate for the first frame of the path
                        continue
                    left_A = True
                pos.append(p)
                vel.append(v)
                if in_A or self.state_B.contains(p):
                    break
            if len(pos) > 2:  # at least one frame between the states
                if in_A:
                    md_state["pos"], md_state["vel"] = pos[-1], vel[-1]
                else:
                    # A transition to B: continue the MD in A from the first frame of the path with new velocities
                    md_state["pos"] = pos[0]
                    md_state["vel"] = self.engine.draw_velocities(pos[0], box, seed=int(rng.integers(1, 2**31 - 1)))
                return np.stack(pos), np.stack(vel), n_frames
            # A direct jump from A into B (not through the region between the interfaces): go back into A.
            # This is not an exit through the interfaces and is not counted as one; the frame in B is counted
            # in frames_in_A, which changes the time in A by one frame per jump (negligible).
            md_state["pos"] = pos[0]
            md_state["vel"] = self.engine.draw_velocities(pos[0], box, seed=int(rng.integers(1, 2**31 - 1)))

    def run(
        self,
        initial_trajectory: Trajectory,
        n_cycles: int = 1000,
        seed: Optional[int] = 42,
        swap: bool = True,
        progress: bool = True,
    ) -> List[TISResult]:
        """Run ``n_cycles`` cycles; the initial path must start in A and cross all interfaces.

        The MD trajectory in A is started from the first frame of the initial path. ``seed`` also seeds the
        Langevin noise of the engine (see :meth:`OpenMMEngine.set_random_seed`), so that a run is reproducible.
        """
        if n_cycles < 0:
            raise ValueError("n_cycles cannot be negative.")
        rng = np.random.default_rng(seed)
        self.engine.set_random_seed(seed)  # also the Langevin noise, so that a run with a given seed is reproducible
        states = [self.state_A, self.state_B]
        n_ens = len(self.interfaces)

        if initial_trajectory.positions is None or initial_trajectory.velocities is None:
            raise ValueError("The initial trajectory must contain positions and velocities.")
        pos0 = initial_trajectory.positions.astype(np.float32)
        vel0 = initial_trajectory.velocities.astype(np.float32)
        if len(vel0) != len(pos0):
            raise ValueError("The initial trajectory must have a velocity frame for every position frame.")
        # a shooting point is an interior frame: the path needs at least one frame between its end points
        if len(pos0) < 3:
            raise ValueError("The initial path must have at least 3 frames.")
        in_A = self.state_A.contains(pos0)
        in_B = self.state_B.contains(pos0)
        lam_max0, reached_B0 = self._describe(pos0)
        ends_in_state = bool(in_A[-1] or in_B[-1])
        interior_ok = not (np.any(in_A[1:-1]) or np.any(in_B[1:-1]))
        if not (in_A[0] and ends_in_state and interior_ok and lam_max0 >= max(self.interfaces)):
            raise ValueError("The initial path must start in A, end in A or B, and cross all interfaces.")
        if len(pos0) > self.engine.n_frames_max:
            raise ValueError("The initial path is longer than the maximum path length n_frames_max of the engine.")
        box = np.zeros((3, 3), dtype=np.float32)
        if initial_trajectory.box_vectors is not None:
            box = initial_trajectory.box_vectors[0].astype(np.float32)

        paths = [dict(pos=pos0, vel=vel0, lam_max=lam_max0, reached_B=reached_B0, cv=self._record(pos0)) for _ in range(n_ens)]
        out = [
            dict(lambda_max=[], reached_B=[], lengths=[], accepted=[], swapped=[], md_frames=[], cv=[])
            for _ in range(n_ens)
        ]

        iterator: Iterable[int] = range(int(n_cycles))
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="TIS cycles")
            except ImportError:
                pass

        md_box = box if initial_trajectory.box_vectors is not None else None
        md_state = dict(pos=pos0[0], vel=vel0[0], frames_in_A=0, box=md_box)
        n_exits = 0

        for cycle in iterator:
            accepted = [False] * n_ens
            n_md = [0] * n_ens
            # First ensemble: a new excursion out of A from the MD trajectory in A
            new_pos, new_vel, n_md[0] = self._next_excursion(md_state, rng)
            lam_max, reached_B = self._describe(new_pos)
            paths[0] = dict(pos=new_pos, vel=new_vel, lam_max=lam_max, reached_B=reached_B, cv=self._record(new_pos))
            accepted[0] = True
            n_exits += 1
            for i in range(1, n_ens):
                path = paths[i]
                pos, vel = path["pos"], path["vel"]
                n_old = len(pos)
                if rng.random() < self.reversal_probability:
                    # Time reversal: a path that returns to A is also a valid path when it is run backward
                    if not path["reached_B"]:
                        paths[i] = dict(path, pos=pos[::-1].copy(), vel=-vel[::-1])
                        paths[i]["cv"] = self._record(paths[i]["pos"])
                        accepted[i] = True
                    continue
                k = int(rng.integers(1, n_old - 1))
                direction = 1 if rng.random() < 0.5 else -1
                n_kept = k + 1 if direction == 1 else n_old - k  # the trial path is at most n_frames_max frames
                seg_pos, seg_vel, _, hit = self.engine.shoot_segment(
                    pos[k], vel[k], md_box, states=states, direction=direction, max_frames=self.engine.n_frames_max - n_kept
                )
                n_md[i] = len(seg_pos)
                if hit is None or (direction == -1 and hit is not self.state_A):
                    continue
                if direction == 1:
                    new_pos = np.concatenate([pos[: k + 1], seg_pos], axis=0)
                    new_vel = np.concatenate([vel[: k + 1], seg_vel], axis=0)
                else:
                    new_pos = np.concatenate([seg_pos, pos[k:]], axis=0)
                    new_vel = np.concatenate([seg_vel, vel[k:]], axis=0)
                lam_max, reached_B = self._describe(new_pos)
                if lam_max < self.interfaces[i]:
                    continue
                if rng.random() < min(1.0, (n_old - 2) / (len(new_pos) - 2)):
                    paths[i] = dict(pos=new_pos, vel=new_vel, lam_max=lam_max, reached_B=reached_B, cv=self._record(new_pos))
                    accepted[i] = True

            swapped = [False] * n_ens
            if swap:
                for i in range(cycle % 2, n_ens - 1, 2):
                    # An excursion of ensemble 0 can be longer than n_frames_max (it is plain MD). It is not swapped:
                    # the ensembles i >= 1 only contain paths of at most n_frames_max frames (such a path could be
                    # shortened by a shooting move, but the reverse move would be impossible).
                    if paths[i]["lam_max"] >= self.interfaces[i + 1] and len(paths[i]["pos"]) <= self.engine.n_frames_max:
                        paths[i], paths[i + 1] = paths[i + 1], paths[i]
                        swapped[i] = swapped[i + 1] = True

            for i in range(n_ens):
                out[i]["lambda_max"].append(paths[i]["lam_max"])
                out[i]["reached_B"].append(paths[i]["reached_B"])
                out[i]["lengths"].append(len(paths[i]["pos"]))
                out[i]["accepted"].append(accepted[i])
                out[i]["swapped"].append(swapped[i])
                out[i]["md_frames"].append(n_md[i])
                out[i]["cv"].append(paths[i]["cv"])

        return [
            TISResult(
                interface=self.interfaces[i],
                lambda_max=np.asarray(out[i]["lambda_max"], dtype=np.float64),
                reached_B=np.asarray(out[i]["reached_B"], dtype=bool),
                lengths=np.asarray(out[i]["lengths"], dtype=np.int32),
                accepted=np.asarray(out[i]["accepted"], dtype=bool),
                swapped=np.asarray(out[i]["swapped"], dtype=bool),
                md_frames=np.asarray(out[i]["md_frames"], dtype=np.int32),
                recorded_cv=np.asarray(out[i]["cv"], dtype=np.float64) if self.record_cv is not None else None,
                timestep_ps=self.engine.snapshot_timestep_ps,
                # (without cycles there is no MD trajectory in A: the flux is then not defined)
                flux_per_ps=(
                    n_exits / (md_state["frames_in_A"] * self.engine.snapshot_timestep_ps)
                    if md_state["frames_in_A"] > 0
                    else np.nan
                ),
            )
            for i in range(n_ens)
        ]

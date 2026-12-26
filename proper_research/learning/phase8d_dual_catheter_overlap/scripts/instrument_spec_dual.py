"""Phase 8D: instrument specification for a homocentric (coaxial) pair of
finite-tip-magnet catheters -- a SMALLER "inner" tube (Tube #1) advanced
through the lumen of a LARGER "outer" tube (Tube #2) placed over it, both
entering the vasculature from the same point. Their internal tip magnets
(ITMs) face OPPOSITE axial directions (per the task's explicit request),
so the same external field pulls/rotates them differently.

PARAMETER PROVENANCE -- read before trusting any number here
--------------------------------------------------------------
The user supplied the actual paper this time (uploaded PDF): Li, Li, Wu,
Chen, Yeerbulati & Xu, "Design and Hierarchical Control of a Homocentric
Variable-Stiffness Magnetic Catheter for Multiarm Robotic Ultrasound-
Assisted Coronary Intervention," IEEE Trans. Robotics 40:2306-2326, 2024
("HVS-MRC"). Every number below is read directly from that paper's own
Table I (p.2309), Table II (p.2312) and Table III (p.2318), not inferred
or borrowed from an adjacent paper as an earlier version of this file did.

Table I (HVS-MRC design specifications) -- only Tube #1 and Tube #2 are
used here (the task asked for TWO catheters); Tube #3 (NG, a 0.8mm OD
solid nitinol guidewire the paper threads through the homocentric channel
for additional stiffening) is NOT modelled -- out of this task's stated
two-catheter scope.

  Tube #1 (-> INNER_SHAFT): OD 1.8mm, ID 1.2mm, E=2.4e-3 GPa=2.4MPa (PDMS).
  Tube #2 (-> OUTER_SHAFT): OD 3.5mm, ID 2.5mm, E=2.4e-3 GPa=2.4MPa (PDMS,
  same material as Tube #1 -- "the first two tubes are made of
  polydimethylsiloxane (PDMS) with variable diameters").

  Cross-check performed, not merely copied: Table I also reports each
  tube's second moment of area I_i directly (0.41 mm^4 for Tube #1, 5.45
  mm^4 for Tube #2). Recomputing I = pi/64*(OD^4-ID^4) from the OD/ID
  above independently gives 0.4134 mm^4 and 5.449 mm^4 -- matches to
  three significant figures, confirming these are plain hollow-circular-
  tube cross-sections and that this file's own ShaftSpec.I_m4 formula
  (inherited unchanged from the Stage 2C instrument_spec.py class) is the
  right one to use here.

Table II (magnetic components):
  EPM (external permanent magnet): OD 30mm, length 30mm, remanence
  B_r=1.45T (the paper's EMMM uses this one magnet for both tubes --
  there is only one EPM in the system, not one per tube).
  ITM (internal tip magnet): OD 2.0mm, ID 1.2mm -- an ANNULAR (ring)
  magnet, not a solid cylinder (its bore lets the homocentric channel/NG
  pass through it), remanence B_r=1.45T (same material as the EPM). The
  paper does NOT state an ITM length -- ASSUMED here as 2.0mm (equal to
  its OD, a generic proportion for a short ring magnet), flagged
  explicitly as an assumption, not a paper value.

  THE OUTER RING IS NOT THE PAPER'S. The paper gives only ONE ITM spec, and
  Tube #1 (OD 1.8mm) does not pass through that ring's 1.2mm bore, so it
  cannot sit at the end of Tube #2. Tube #2 therefore carries a ring as wide
  as itself, OD 3.5mm, ID 2.5mm, length 1.0mm (assumed), of the same
  material; its moment is 1.17 times that of the paper's ring. The
  environment variable DUAL_CATHETER_RING=paper puts the paper's ring back
  on both tubes. Each ring has its own folder for results. Those of the
  paper's ring were made with the scripts of commit 5635fd01, in which each
  tip magnet is a point dipole for the other one.

Table III (EMMM/EPM operating range): EPM effective range 20-100mm,
EPM effective strength 20-80mT -- this REPLACES the unrelated existing
project's single-catheter domain (180-250mm, calibrated for an unrelated,
much larger 100mm/100mm/0.80T external magnet convention used elsewhere
in this repository) for THIS module's own demo domain.

These ARE now paper values (not placeholders) for every field except:
ITM length (assumed, stated above), the outer ring (above) and the shaft
Poisson's ratio (the paper does not state one; nu=0.48 is used here as a
generic silicone-elastomer value, close to incompressible, for computing
GJ from the paper's own E -- flagged as an assumption, not a paper value,
exactly like the ITM length).

WHAT IS SIMULATED. The environment variable DUAL_CATHETER_SETUP chooses one
of SETUPS below: the size of the external magnet, whether the two ring magnets
have a weight, and where a piece of the beam bends. The external magnet of the
paper (30 x 30 mm) can carry the weight of the rings in few places, so the
first setup has one of 50 x 50 mm, of the same material. "30mm_weightless" and
"50mm_weightless" have the same magnets, but rings without a weight: they show
what the weight changes. "first_round" is the first round of studies (scripts
of commit e3007fd0): without the weight, and with a beam that bends at the end
of each piece. Each setup has its own folder for results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from proper_research.learning.phase8c_tipmagnet_catheter.scripts.instrument_spec import ShaftSpec

MU0 = 4e-7 * np.pi

ASSUMED_POISSON_RATIO = 0.48    # not in the paper; generic near-incompressible silicone value
ASSUMED_ITM_LENGTH_M = 2.0e-3   # not in the paper; equal to the ITM's own stated OD


@dataclass(frozen=True)
class Setup:
    folder: str                 # added to the name of the folder for results
    epm_mm: float               # diameter and length of the external magnet
    weight: bool                # of the ring magnets
    bend_at: float              # a piece of the beam bends at this part of its length: 0.5 its middle, 1 its end


SETUPS = {"50mm": Setup("_weight_50mm", 50.0, True, 0.5), "30mm": Setup("_weight_30mm", 30.0, True, 0.5),
          "50mm_weightless": Setup("_no_weight_50mm", 50.0, False, 0.5), "30mm_weightless": Setup("_no_weight_30mm", 30.0, False, 0.5),
          "first_round": Setup("", 30.0, False, 1.0)}
SETUP = SETUPS[os.environ.get("DUAL_CATHETER_SETUP", "50mm")]

GRAVITY = 9.81                  # m/s^2
MAGNET_DENSITY = 7500.0         # kg/m^3, of sintered NdFeB
BLOOD_DENSITY = 1060.0          # kg/m^3. The tubes are not weighed: cured PDMS has 1030, so in blood 3 % of their weight is left

# ---------------------------------------------------------------------------
# Tube #1 -> INNER_SHAFT (Table I, column "Tube #1"). Smaller, advanced
# further through Tube #2's lumen.
# ---------------------------------------------------------------------------
INNER_SHAFT = ShaftSpec(
    outer_diameter_m=1.8e-3,
    inner_diameter_m=1.2e-3,
    youngs_modulus_pa=2.4e6,     # 2.4e-3 GPa, Table I
    poisson_ratio=ASSUMED_POISSON_RATIO,
)

# ---------------------------------------------------------------------------
# Tube #2 -> OUTER_SHAFT (Table I, column "Tube #2"). Larger, placed OVER
# Tube #1 -- its lumen (ID 2.5mm) clears Tube #1's OD (1.8mm) with ~0.35mm
# one-sided radial play.
# ---------------------------------------------------------------------------
OUTER_SHAFT = ShaftSpec(
    outer_diameter_m=3.5e-3,
    inner_diameter_m=2.5e-3,
    youngs_modulus_pa=2.4e6,     # same PDMS, Table I
    poisson_ratio=ASSUMED_POISSON_RATIO,
)

assert OUTER_SHAFT.inner_diameter_m > INNER_SHAFT.outer_diameter_m, \
    "outer catheter lumen must clear the inner catheter's outer diameter"


@dataclass(frozen=True)
class RingMagnetSpec:
    """An ANNULAR (ring) permanent magnet -- the paper's ITM geometry
    (Table II: OD 2.0mm, ID 1.2mm), distinct from the solid-cylinder
    TipMagnetSpec in the single-catheter Stage 2C instrument_spec.py,
    which cannot represent a bore."""
    outer_diameter_m: float
    inner_diameter_m: float
    length_m: float
    remanence_t: float
    magnetization_axis_body: tuple  # unit vector, body frame

    @property
    def volume_m3(self) -> float:
        return (np.pi / 4.0) * (self.outer_diameter_m**2 - self.inner_diameter_m**2) * self.length_m

    @property
    def magnetization_a_per_m(self) -> float:
        return self.remanence_t / MU0

    @property
    def moment_a_m2(self) -> float:
        return self.magnetization_a_per_m * self.volume_m3

    @property
    def weight_n(self) -> float:
        """In blood: less the weight of the blood whose place it takes. The hole is full of blood."""
        return (MAGNET_DENSITY - BLOOD_DENSITY) * self.volume_m3 * GRAVITY if SETUP.weight else 0.0


# Table II: ITM OD=2.0mm, ID=1.2mm, remanence 1.45T (same material as EPM).
# Length not given by the paper -- ASSUMED_ITM_LENGTH_M, see module docstring.
INNER_MAGNET = RingMagnetSpec(
    outer_diameter_m=2.0e-3, inner_diameter_m=1.2e-3, length_m=ASSUMED_ITM_LENGTH_M,
    remanence_t=1.45, magnetization_axis_body=(-1.0, 0.0, 0.0),   # forward-facing
)
RING = os.environ.get("DUAL_CATHETER_RING", "wide")               # see THE OUTER RING IS NOT THE PAPER'S above
RESULTS = "phase8d_dual_catheter_overlap" + {"wide": "_wide_ring", "paper": ""}[RING] + SETUP.folder        # folder in learning/runs
OUTER_MAGNET = RingMagnetSpec(
    **{"wide": dict(outer_diameter_m=3.5e-3, inner_diameter_m=2.5e-3, length_m=1.0e-3),
       "paper": dict(outer_diameter_m=2.0e-3, inner_diameter_m=1.2e-3, length_m=ASSUMED_ITM_LENGTH_M)}[RING],
    remanence_t=1.45, magnetization_axis_body=(1.0, 0.0, 0.0),    # REVERSED, per the task
)
# Smallest L_inner - L_outer that the two magnets have room for: the inner one slides into a ring with a wide bore, but stops in front of a narrow one.
CLOSEST_TIPS_M = 0.0 if OUTER_MAGNET.inner_diameter_m > INNER_MAGNET.outer_diameter_m else OUTER_MAGNET.length_m


@dataclass(frozen=True)
class CylinderMagnetSpec:
    """Solid-cylinder magnet, for the EPM (Table II: OD 30mm, length
    30mm, remanence 1.45T) -- the SAME field-source formula convention
    already used project-wide (dipole_field_from_source), just with this
    paper's own EPM geometry/material instead of the unrelated existing
    project's 100mm/100mm/0.80T external magnet."""
    outer_diameter_m: float
    length_m: float
    remanence_t: float

    @property
    def volume_m3(self) -> float:
        return np.pi * (self.outer_diameter_m / 2.0) ** 2 * self.length_m

    @property
    def magnetization_a_per_m(self) -> float:
        return self.remanence_t / MU0

    @property
    def moment_a_m2(self) -> float:
        return self.magnetization_a_per_m * self.volume_m3


EPM = CylinderMagnetSpec(outer_diameter_m=1e-3 * SETUP.epm_mm, length_m=1e-3 * SETUP.epm_mm, remanence_t=1.45)      # the paper's: 30 x 30 mm
EPM_CLEARANCE_M = 1e-3 * np.ceil(0.5e3 * np.hypot(EPM.outer_diameter_m, EPM.length_m))        # from its middle to anything it may not touch: 22 or 36 mm

# Table III: EPM effective range 20-100mm -- REPLACES the unrelated
# existing project's 180-250mm single-catheter domain for this module.
EPM_R_MIN_M, EPM_R_MAX_M = 0.020, 0.100


def radial_clearance_m() -> float:
    """One-sided radial gap between Tube #1's outer surface and Tube #2's
    inner (lumen) surface, assuming concentric placement -- a sanity
    number, not a contact model."""
    return 0.5 * (OUTER_SHAFT.inner_diameter_m - INNER_SHAFT.outer_diameter_m)


if __name__ == "__main__":
    for name, shaft in [("INNER (Tube #1)", INNER_SHAFT), ("OUTER (Tube #2)", OUTER_SHAFT)]:
        print(f"{name}: OD={shaft.outer_diameter_m*1000:.2f}mm ID={shaft.inner_diameter_m*1000:.2f}mm "
              f"I={shaft.I_m4*1e12:.4f}mm^4 EI={shaft.EI:.4e} N m^2 GJ={shaft.GJ:.4e} N m^2")
    for name, magnet in [("INNER ITM", INNER_MAGNET), ("OUTER ITM", OUTER_MAGNET)]:
        print(f"{name}: OD={magnet.outer_diameter_m*1000:.2f}mm ID={magnet.inner_diameter_m*1000:.2f}mm "
              f"L={magnet.length_m*1000:.2f}mm moment={magnet.moment_a_m2:.4e} A m^2 "
              f"axis={magnet.magnetization_axis_body} weight in blood={magnet.weight_n*1000:.3f} mN")
    print(f"EPM: OD={EPM.outer_diameter_m*1000:.1f}mm L={EPM.length_m*1000:.1f}mm "
          f"moment={EPM.moment_a_m2:.4e} A m^2")
    print(f"radial clearance (Tube1-in-Tube2): {radial_clearance_m()*1000:.3f} mm")
    print(f"EPM effective range: {EPM_R_MIN_M*1000:.0f}-{EPM_R_MAX_M*1000:.0f} mm")

"""Offline tests of the autopilot's decisions: no game connection."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dunamilan"))
import autopilot as ap
from autopilot import State

DUNA_MU, DUNA_R = 3.0136321e11, 320_000.0


class Phases(unittest.TestCase):
    def phase(self, *args, **kw):
        return ap.mission_phase(State(*args, **kw))

    def test_whole_mission_in_order(self):
        self.assertEqual(self.phase("Kerbin", "pre_launch", 4, -600_000, 1.0), "launch")
        self.assertEqual(self.phase("Kerbin", "orbiting", 1, 81_000, .01), "eject")
        self.assertEqual(self.phase("Kerbin", "orbiting", 0, 81_000, .01), "eject")
        self.assertEqual(self.phase("Kerbin", "escaping", 0, 80_000, 1.3, leaving=True), "depart")
        self.assertEqual(self.phase("Sun", "escaping", 0, 1.3e10, .2), "cruise")
        self.assertEqual(self.phase("Duna", "escaping", 0, 80_000, 1.5), "capture")
        self.assertEqual(self.phase("Duna", "orbiting", 0, 78_000, .3, apoapsis=300_000), "duna_orbit")
        self.assertEqual(self.phase("Duna", "orbiting", 0, 296_000, .002, apoapsis=304_000), "science_orbit")

    def test_pad_as_read_in_the_game(self):
        """06.12.2026: craft stages 5-2 are 3-0 in the game, the pad reads 4
        (measured on Kerbolsegler, same launcher and probe)."""
        self.assertEqual(self.phase("Kerbin", "pre_launch", 4, -598_435, 1.0), "launch")
        with self.assertRaises(ap.FlightError):
            self.phase("Kerbin", "pre_launch", 6, -598_435, 1.0)

    def test_hyperbola_without_next_patch_is_departure(self):
        # Flight 3: kRPC had no next patch for a moment after the save.
        self.assertEqual(self.phase("Kerbin", "escaping", 0, 92_000, 1.06, leaving=False), "depart")

    def test_mun_flyby_on_the_way_out_is_departure(self):
        self.assertEqual(self.phase("Mun", "escaping", 0, 157_000, 6.6), "depart")

    def test_elliptic_orbit_that_leaves_kerbin_is_departure(self):
        self.assertEqual(self.phase("Kerbin", "orbiting", 0, 80_000, .98, leaving=True), "depart")

    def test_states_without_automatic_continuation(self):
        for args in (("Kerbin", "flying", 3, -500_000, .9),         # ascent interrupted
                     ("Kerbin", "sub_orbital", 0, 30_000, .2),      # parking orbit too low
                     ("Kerbin", "landed", 4, -600_000, 1.0),        # rolled out but not pre_launch
                     ("Duna", "sub_orbital", 0, 20_000, .1),        # transfer stage in the air
                     ("Sun", "orbiting", 1, 1e10, .1)):              # core still attached around the Sun
            with self.assertRaises(ap.FlightError, msg=args):
                self.phase(*args)

    def test_goals(self):
        self.assertTrue(ap.should_stop("orbit", "eject"))
        self.assertFalse(ap.should_stop("orbit", "launch"))
        self.assertTrue(ap.should_stop("arrive", "duna_orbit"))
        self.assertFalse(ap.should_stop("polar", "duna_orbit"))
        self.assertTrue(ap.should_stop("polar", "science_orbit"))


class Warp(unittest.TestCase):
    def test_long_waits_use_the_highest_rate(self):
        self.assertEqual(ap.warp_factor_for(194 * 21600, .2), 7)
        self.assertEqual(ap.warp_factor_for(194 * 21600, .2, maximum=4), 4)

    def test_close_to_the_target_slows_down(self):
        self.assertEqual(ap.warp_factor_for(3, .2), 0)
        self.assertEqual(ap.warp_factor_for(40, .2), 1)
        self.assertEqual(ap.warp_factor_for(60_000, .2), 6)


class Burns(unittest.TestCase):
    def test_capture_to_300_km_from_hyperbola(self):
        rp = DUNA_R + 80_000
        v_inf = 891.0
        sma = -DUNA_MU / v_inf ** 2
        dv = ap.capture_delta_v(DUNA_MU, rp, sma, DUNA_R + 300_000)
        self.assertLess(dv, 0)
        self.assertTrue(400 < -dv < 700, dv)

    def test_transfer_stage_covers_ejection_corrections_and_capture(self):
        # Masses from craft/Dunabussard-checks.json: lander 2.495 t, transfer 5.115 t (4 t fuel).
        dv = ap.rocket_delta_v(7.61, 4.0, 345)
        self.assertGreater(dv, 1055 + 100 + 652 + 300)


class BurnPrecision(unittest.TestCase):
    def test_small_corrections_are_flown_almost_completely(self):
        self.assertLessEqual(ap.burn_tolerance(.8), .05)
        self.assertLess(ap.burn_tolerance(7.2), .2)
        self.assertEqual(ap.burn_tolerance(1100), .5)   # big burns: as before

    def test_direction_swing_at_the_end_is_not_a_fault(self):
        # 06.12.2026: 4.3 m/s correction, alignment 10.4° off near its end.
        self.assertTrue(ap.residual_is_noise(.4, 4.3))
        self.assertFalse(ap.residual_is_noise(3.0, 4.3))
        self.assertFalse(ap.residual_is_noise(200, 1030))   # real problem mid-burn
        self.assertTrue(ap.residual_is_noise(90, 1030))


class CourseSearch(unittest.TestCase):
    def test_moon_flyby_is_avoided(self):
        # Flight 2, 06.12.2026: in the band, but through Ike's sphere first.
        clean = ap.Course(periapsis=80_000, v_inf=900, time_to_go=30 * 21600)
        through_ike = ap.Course(periapsis=80_000, v_inf=900, time_to_go=30 * 21600, flyby="Ike")
        self.assertGreater(ap.course_cost(through_ike, 0), ap.course_cost(clean, 5) + 50)

    def test_capture_cost_matches_the_game(self):
        # 06.12.2026, Duna arrival: v_inf 2,130 m/s, periapsis 66 km, the game's
        # capture to 80 x 300 km needed 1,489 m/s. The planned transfer: v_inf 891 m/s.
        fast = ap.course_cost(ap.Course(periapsis=66_252, v_inf=2130, inclination=90), 0)
        self.assertAlmostEqual(fast, 1489, delta=15)
        planned = ap.course_cost(ap.Course(periapsis=80_000, v_inf=891, inclination=90), 0)
        self.assertTrue(400 < planned < 700, planned)

    def test_early_fast_encounter_loses_against_the_planned_near_miss(self):
        fast_hit = ap.Course(periapsis=80_000, v_inf=2130)
        slow_miss = ap.Course(miss=5e7, v_inf=891, time_to_go=200 * 21600)
        self.assertLess(ap.course_cost(slow_miss, 1055), ap.course_cost(fast_hit, 1110))

    def test_periapsis_outside_the_band_costs_extra(self):
        inside = ap.course_cost(ap.Course(periapsis=100_000, v_inf=900), 0)
        impact = ap.course_cost(ap.Course(periapsis=-200_000, v_inf=900), 0)
        far = ap.course_cost(ap.Course(periapsis=3_000_000, v_inf=900), 0)
        self.assertLess(inside, impact)
        self.assertLess(inside, far)
        # Inside the band the exact height hardly matters (no burn to chase 80 km).
        self.assertLess(abs(inside - ap.course_cost(ap.Course(periapsis=80_000, v_inf=900), 0)), 15)

    def test_correcting_a_near_miss_early_pays_off(self):
        # 06.12.2026: at weight x1 a 1 m/s correction looked exactly as good as
        # none, and the search never left 0 m/s with a 228,000 km miss.
        ttg = 260 * 21600
        miss = ap.Course(miss=2.28e8, v_inf=835, time_to_go=ttg)
        for dv in (1.0, 20.0):
            better = ap.Course(miss=2.28e8 - dv * ttg, v_inf=835, time_to_go=ttg)
            self.assertLess(ap.course_cost(better, dv), ap.course_cost(miss, 0))

    def test_grazing_encounter_costs_about_the_same_as_grazing_miss(self):
        ttg, soi = 100 * 21600, 47_921_949
        graze_in = ap.course_cost(ap.Course(periapsis=soi - 400_000, v_inf=835, time_to_go=ttg), 0)
        graze_out = ap.course_cost(ap.Course(miss=soi, v_inf=835, time_to_go=ttg), 0)
        self.assertLess(abs(graze_in - graze_out), 5)

    def test_too_low_is_penalised_even_far_from_duna(self):
        ttg = 20 * 21600
        low = ap.course_cost(ap.Course(periapsis=48_000, v_inf=893, time_to_go=ttg), .8)
        high = ap.course_cost(ap.Course(periapsis=827_000, v_inf=893, time_to_go=ttg), 0)
        inside = ap.course_cost(ap.Course(periapsis=70_000, v_inf=893, time_to_go=ttg), 1.0)
        self.assertLess(inside, low)
        self.assertGreater(low - inside, 10)

    def test_no_course_is_infinitely_bad(self):
        self.assertEqual(ap.course_cost(None, 0), math.inf)

    def test_compass_search_finds_a_shifted_minimum(self):
        target = (12.4, -37.0, 3.2)
        f = lambda x: sum((a - b) ** 2 for a, b in zip(x, target))
        x, score, evals = ap.compass_search(f, (0, 0, 0), (50, 20, 5, 1, .2), max_evals=600)
        self.assertLess(score, .1)
        self.assertLessEqual(evals, 600)

    def test_compass_search_with_per_axis_steps(self):
        f = lambda x: ((x[0] - 1234) / 100) ** 2 + (x[1] - 7.5) ** 2
        x, score, _ = ap.compass_search(f, (1000, 0), [(100, 5), (10, 1), (1, .1)])
        self.assertAlmostEqual(x[0], 1234, delta=1)
        self.assertAlmostEqual(x[1], 7.5, delta=.1)

    def test_compass_search_respects_the_budget(self):
        calls = []
        f = lambda x: calls.append(x) or -x[0]     # never converges
        ap.compass_search(f, (0,), (1,), max_evals=25)
        self.assertEqual(len(calls), 25)


class Ascent(unittest.TestCase):
    def test_staging_rules_of_the_ascent(self):
        self.assertFalse(ap.booster_separation_ready(.05, 12_000, 4000))
        self.assertTrue(ap.booster_separation_ready(.05, 16_000, 4000))
        self.assertFalse(ap.fairing_jettison_ready(45_000, 900))
        self.assertTrue(ap.fairing_jettison_ready(61_000, 10))


class MoonOnTheWay(unittest.TestCase):
    @staticmethod
    def chain(*names):
        from types import SimpleNamespace as NS
        orbit = None
        for name in reversed(names):
            orbit = NS(body=NS(name=name), next_orbit=orbit)
        return orbit

    def test_flights(self):
        moon = ap.Mission.moon_on_the_way
        self.assertIsNone(moon(self.chain("Kerbin", "Sun", "Duna")))
        self.assertEqual(moon(self.chain("Kerbin", "Mun", "Kerbin", "Sun")), "Mun")   # flight 3
        self.assertEqual(moon(self.chain("Sun", "Duna", "Ike", "Duna")), "Ike")       # flight 2
        self.assertIsNone(moon(self.chain("Mun", "Kerbin", "Sun")))   # already inside it
        self.assertIsNone(moon(self.chain("Duna")))


class Polar(unittest.TestCase):
    def test_polar_costs_nothing(self):
        self.assertAlmostEqual(ap.polar_penalty(90), 0)
        self.assertAlmostEqual(ap.polar_penalty(84), ap.polar_penalty(96))

    def test_equatorial_arrival_is_expensive(self):
        self.assertGreater(ap.polar_penalty(5), 10 * ap.polar_penalty(84))

    def test_science_orbit(self):
        self.assertTrue(ap.science_orbit_reached(296_000, 304_000))
        self.assertFalse(ap.science_orbit_reached(80_000, 300_000))


class SolarPower(unittest.TestCase):
    """Kerbolsegler flight 1 (06.12.2026, same probe): panels stayed retracted."""
    def test_retracted_panels_are_refused(self):
        self.assertEqual(ap.solar_power_problem("Sun", [(False, 0.0, 0.0), (False, 0.0, 0.0)]),
                         "solar panels not extended")

    def test_planet_shadow_is_fine_once_extended(self):
        for body in ("Kerbin", "Duna"):
            self.assertIsNone(ap.solar_power_problem(body, [(True, 0.0, 0.0), (True, 0.0, 0.0)]))

    def test_sun_needs_power(self):
        self.assertIsNotNone(ap.solar_power_problem("Sun", [(True, 0.0, 0.0)]))
        self.assertIsNone(ap.solar_power_problem("Sun", [(True, 6.1, 1.0), (True, 6.1, 1.0)]))


class FaceSun(unittest.TestCase):
    """Dunamilan flight 1 (07.12.2026): fixed OX-4L panels, nose on the orbit normal."""
    def test_roll_from_the_game(self):
        # roll 0 -> Sun at (0.315, -0.008, 0.949); the game then confirmed -18.4.
        self.assertAlmostEqual(ap.roll_to_face_sun(0, (0.315, -0.008, 0.949)), -18.4, delta=.2)
        # wrong way (roll +18.4) leads back to the same roll
        self.assertAlmostEqual(ap.roll_to_face_sun(18.4, (0.598, -0.008, 0.801)), -18.4, delta=.4)

    def test_already_facing(self):
        self.assertAlmostEqual(ap.roll_to_face_sun(-18.4, (0.0, 0.0, 1.0)), -18.4)

    def test_sun_on_the_shaded_side_turns_half_round(self):
        self.assertAlmostEqual(abs(ap.roll_to_face_sun(0, (0.0, 0.0, -1.0))), 180)

    def test_result_stays_in_range(self):
        for roll in (-170, 0, 170):
            for sun in ((1, 0, 0), (-1, 0, 0), (.7, 0, -.7)):
                self.assertTrue(-180 <= ap.roll_to_face_sun(roll, sun) < 180)


if __name__ == "__main__":
    unittest.main()


class EncounterBeatsMiss(unittest.TestCase):
    """Dunamilan flight 1 (07.12.2026): misses of 48,000 km (SOI 47,900 km) won,
    because only an encounter paid the polar penalty."""
    def test_equatorial_encounter_beats_a_near_miss(self):
        ttg = 20 * 21_600.0
        miss = ap.course_cost(ap.Course(miss=48_376_000, v_inf=870, time_to_go=ttg), 0)
        hit = ap.course_cost(ap.Course(periapsis=80_000, v_inf=870, time_to_go=ttg, inclination=0), 40)
        self.assertLess(hit, miss)

    def test_polar_encounter_still_best(self):
        ttg = 20 * 21_600.0
        polar = ap.course_cost(ap.Course(periapsis=80_000, v_inf=870, time_to_go=ttg, inclination=90), 0)
        flat = ap.course_cost(ap.Course(periapsis=80_000, v_inf=870, time_to_go=ttg, inclination=10), 0)
        self.assertLess(polar + 500, flat)

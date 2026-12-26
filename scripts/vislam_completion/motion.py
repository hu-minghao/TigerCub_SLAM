"""Preintegrate measured IMU packets for the two offline optimizers."""
import numpy as np
import gtsam as g
from gtsam.symbol_shorthand import B, V, X

from .inertial import exp
from .tracks import sensor, transform


def sigmas(*values):
    return g.noiseModel.Diagonal.Sigmas(np.repeat(np.asarray(values, float), 3))


def pose(r, p):
    return g.Pose3(g.Rot3(r), p)


def bias(job, state):
    # GTSAM bias order is accelerometer then gyroscope. The first pass
    # applies the calibrated response to the bias-subtracted gyro.
    return g.imuBias.ConstantBias(state.ba, job.imu.response @ state.bg)


class Motion:
    def __init__(self, job):
        self.job = job
        imu = sensor(job.dataset / "imu0/sensor.yaml")
        scale = job.info.get("multiview_refinement_noise", {})
        gyro = float(imu["gyroscope_noise_density"]) * scale.get("gyro", 1.)
        accel = float(imu["accelerometer_noise_density"]) * scale.get("accel", 1.)
        self.bg = float(imu["gyroscope_random_walk"]) * scale.get("gyro_walk", 1.)
        self.ba = float(imu["accelerometer_random_walk"]) * scale.get("accel_walk", 1.)
        if not all(np.isfinite(v) and v > 0 for v in (gyro, accel, self.bg, self.ba)):
            raise ValueError("Positive IMU noise densities and bias walks required")
        self.gyro_var = gyro**2
        self.accel_var = accel**2
        self.params = self.parameters(1.)
        self.period_ns = float(np.median(np.diff(job.imu.t)))
        self.t = job.time + job.offset_ns

    def parameters(self, variance_scale):
        params = g.PreintegrationParams(self.job.gravity)
        params.setGyroscopeCovariance(np.eye(3)*self.gyro_var*variance_scale)
        params.setAccelerometerCovariance(np.eye(3)*self.accel_var*variance_scale)
        params.setIntegrationCovariance(np.eye(3)*1.e-9)
        return params

    def add(self, graph, i, j, state, constant_bias=None):
        imu = self.job.imu
        dt, w, a = imu.samples(self.t[i], self.t[j])
        params = self.params
        held = max(abs(imu.held_ns(self.t[k])) for k in (i, j))
        if held:
            # A held reading is fully correlated with the end sample. Add
            # variance proportional to its squared duration to this edge.
            params = self.parameters(1. + held**2 / (self.period_ns*(self.t[j]-self.t[i])))
        delta = g.PreintegratedImuMeasurements(params, bias(self.job, state))
        # GTSAM applies the start-of-sample rotation to specific force.
        # Transport the midpoint accelerometer reading to that frame.
        half = exp(.5*((w-state.bg) @ imu.response.T)*dt[:, None])
        measured = transform(half, a-state.ba) + state.ba
        for h, omega, acc in zip(dt, w @ imu.response.T, measured):
            delta.integrateMeasurement(acc, omega, h)
        key = i if constant_bias is None else constant_bias
        graph.add(g.ImuFactor(X(i), V(i), X(j), V(j), B(key), delta))
        if constant_bias is not None:
            return
        root = np.sqrt(dt.sum())
        graph.add(g.BetweenFactorConstantBias(
            B(i), B(j), g.imuBias.ConstantBias(), sigmas(self.ba*root, self.bg*root)))

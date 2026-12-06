"""Waveform and frame parameters for the simulated FMCW radar."""

from dataclasses import dataclass

SPEED_OF_LIGHT = 299_792_458.0  # m/s


@dataclass(frozen=True)
class RadarConfig:
    """Use contiguous up-chirps and sample the full ramp at a uniform rate."""

    carrier_hz: float = 77e9
    bandwidth_hz: float = 300e6
    chirp_duration_s: float = 40e-6
    samples_per_chirp: int = 256
    chirps_per_frame: int = 128
    frame_period_s: float = 0.050

    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / self.carrier_hz

    @property
    def chirp_slope_hz_s(self) -> float:
        return self.bandwidth_hz / self.chirp_duration_s

    @property
    def sample_rate_hz(self) -> float:
        return self.samples_per_chirp / self.chirp_duration_s

    @property
    def burst_duration_s(self) -> float:
        return self.chirp_duration_s * self.chirps_per_frame

    @property
    def range_resolution_m(self) -> float:
        return SPEED_OF_LIGHT / (2 * self.bandwidth_hz)

    @property
    def max_range_m(self) -> float:
        """Nominal range limit for a stationary return at the ADC Nyquist edge."""
        return SPEED_OF_LIGHT * self.sample_rate_hz / (4 * self.chirp_slope_hz_s)

    @property
    def velocity_resolution_mps(self) -> float:
        return self.wavelength_m / (2 * self.burst_duration_s)

    @property
    def max_velocity_mps(self) -> float:
        return self.wavelength_m / (4 * self.chirp_duration_s)

    def print_summary(self) -> None:
        """Print waveform settings and nominal FFT bin spacings."""
        print(
            "FMCW radar configuration\n"
            f"  Carrier frequency        {self.carrier_hz / 1e9:.2f} GHz\n"
            f"  Sweep bandwidth          {self.bandwidth_hz / 1e6:.2f} MHz\n"
            f"  Chirp duration / PRI     {self.chirp_duration_s * 1e6:.2f} us\n"
            f"  ADC samples per chirp    {self.samples_per_chirp}\n"
            f"  Chirps per frame         {self.chirps_per_frame}\n"
            f"  Frame period             {self.frame_period_s * 1e3:.2f} ms\n"
            f"  Burst duration           {self.burst_duration_s * 1e3:.2f} ms\n"
            f"  ADC sample rate          {self.sample_rate_hz / 1e6:.2f} MS/s\n"
            f"  Wavelength               {self.wavelength_m * 1e3:.4f} mm\n"
            f"  Chirp slope              {self.chirp_slope_hz_s / 1e12:.2f} MHz/us\n"
            f"  Range resolution         {self.range_resolution_m:.4f} m\n"
            f"  Max nominal range        {self.max_range_m:.4f} m\n"
            f"  Velocity resolution      {self.velocity_resolution_mps:.4f} m/s\n"
            f"  Max unambiguous |v|      {self.max_velocity_mps:.4f} m/s"
        )

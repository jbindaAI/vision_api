#!/usr/bin/env python3
"""Vision API Usage Simulator.

Simulates realistic API usage with variable intensity patterns over a specified
duration. Unlike performance/stress tests, this focuses on mimicking natural
usage patterns with moderate request rates.

================================================================================
REQUIREMENTS
================================================================================

Dependencies (install via pip):
    - httpx>=0.27    Async HTTP client
    - rich>=13.0     Terminal formatting and live display

The API must be running and accessible at the specified base URL.
Images directory must contain .jpg or .png files.

================================================================================
COMMAND LINE ARGUMENTS
================================================================================

Required:
    --duration MINUTES      How long to run the simulation (in minutes)

Optional:
    --base-rate RPM         Base requests per minute (default: 30)
                            The actual rate varies based on the intensity pattern.

    --pattern PATTERN       Intensity pattern that controls request rate variation:
                              constant - Steady rate, no variation (default)
                              sine     - Smooth oscillation (0.5x to 1.5x base rate)
                              random   - Random fluctuations (0.3x to 1.7x base rate)

    --endpoint ENDPOINT     Which API endpoint(s) to target:
                              all            - Rotate through all endpoints (default)
                              classification - Image classification only
                              detection      - Object detection only
                              segmentation   - Image segmentation only

    --base-url URL          API base URL (default: http://127.0.0.1)

    --images-dir PATH       Path to directory containing test images
                            (default: example_images/ relative to repo root)

================================================================================
USAGE EXAMPLES
================================================================================

Basic 5-minute simulation with default settings:
    ./simulate_usage.py --duration 5

10-minute simulation with sine wave pattern at 60 RPM:
    ./simulate_usage.py --duration 10 --pattern sine --base-rate 60

15-minute simulation targeting only the detection endpoint:
    ./simulate_usage.py --duration 15 --endpoint detection

Random intensity pattern with custom images directory:
    ./simulate_usage.py --duration 5 --pattern random --images-dir /path/to/images

Using a different API URL:
    ./simulate_usage.py --duration 5 --base-url http://localhost:8080

================================================================================
OUTPUT
================================================================================

The script displays a live status panel showing:
    - Progress and time remaining
    - Current intensity multiplier
    - Requests sent (successful/failed)
    - Current requests per minute (RPM)
    - Average latency

After completion (or Ctrl+C), a summary report is printed with:
    - Total duration and completion percentage
    - Request statistics (total, success rate, latency percentiles)
    - Breakdown by endpoint
    - Error breakdown (if any failures occurred)
"""

from __future__ import annotations

import argparse
import asyncio
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

import httpx
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

BANNER = r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   ██╗   ██╗███████╗ █████╗  ██████╗ ███████╗                                 ║
║   ██║   ██║██╔════╝██╔══██╗██╔════╝ ██╔════╝                                 ║
║   ██║   ██║███████╗███████║██║  ███╗█████╗                                   ║
║   ██║   ██║╚════██║██╔══██║██║   ██║██╔══╝                                   ║
║   ╚██████╔╝███████║██║  ██║╚██████╔╝███████╗                                 ║
║    ╚═════╝ ╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝                                 ║
║                                                                              ║
║               S I M U L A T O R                                              ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

ENDPOINTS = ["classification", "detection", "segmentation"]

EndpointType = Literal["classification", "detection", "segmentation", "all"]


class IntensityPattern(Enum):
    """Available intensity patterns for the simulation."""

    CONSTANT = "constant"
    SINE = "sine"
    RANDOM = "random"


@dataclass
class PatternConfig:
    """Configuration for an intensity pattern."""

    name: str
    description: str
    color: str


PATTERN_CONFIGS: dict[IntensityPattern, PatternConfig] = {
    IntensityPattern.CONSTANT: PatternConfig(
        name="CONSTANT",
        description="Steady rate throughout the simulation",
        color="green",
    ),
    IntensityPattern.SINE: PatternConfig(
        name="SINE WAVE",
        description="Smooth oscillation between 0.5x and 1.5x base rate",
        color="cyan",
    ),
    IntensityPattern.RANDOM: PatternConfig(
        name="RANDOM",
        description="Random fluctuations between 0.3x and 1.7x base rate",
        color="magenta",
    ),
}


@dataclass
class RequestResult:
    """Result of a single request."""

    endpoint: str
    status_code: int
    latency: float
    success: bool
    timestamp: float
    error: str | None = None


@dataclass
class SimulationStats:
    """Statistics collector for the simulation."""

    results: list[RequestResult] = field(default_factory=list)
    start_time: float = field(default_factory=time.perf_counter)
    intensity_samples: list[tuple[float, float]] = field(default_factory=list)

    def add(self, result: RequestResult) -> None:
        self.results.append(result)

    def record_intensity(self, elapsed: float, intensity: float) -> None:
        self.intensity_samples.append((elapsed, intensity))

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def failures(self) -> int:
        return sum(1 for r in self.results if not r.success)

    @property
    def success_rate(self) -> float:
        if not self.results:
            return 100.0
        return self.successes / len(self.results) * 100

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start_time

    @property
    def rpm(self) -> float:
        if self.elapsed == 0:
            return 0.0
        return self.total / self.elapsed * 60

    def latencies(self, endpoint: str | None = None) -> list[float]:
        if endpoint:
            return [r.latency for r in self.results if r.endpoint == endpoint and r.success]
        return [r.latency for r in self.results if r.success]

    def percentile(self, p: float, endpoint: str | None = None) -> float:
        lats = self.latencies(endpoint)
        if not lats:
            return 0.0
        sorted_lats = sorted(lats)
        idx = int(len(sorted_lats) * p / 100)
        return sorted_lats[min(idx, len(sorted_lats) - 1)]

    def endpoint_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.results:
            counts[r.endpoint] = counts.get(r.endpoint, 0) + 1
        return counts

    def error_breakdown(self) -> dict[str, int]:
        errors: dict[str, int] = {}
        for r in self.results:
            if not r.success and r.error:
                errors[r.error] = errors.get(r.error, 0) + 1
        return errors

    def avg_intensity(self) -> float:
        if not self.intensity_samples:
            return 1.0
        return statistics.mean(i for _, i in self.intensity_samples)


class UsageSimulator:
    """Simulates realistic API usage with variable intensity."""

    def __init__(
        self,
        base_url: str,
        images_dir: Path,
        duration_minutes: float,
        base_rate: float,
        pattern: IntensityPattern,
        endpoint: EndpointType,
    ):
        self.base_url = base_url.rstrip("/")
        self.images_dir = images_dir
        self.duration_seconds = duration_minutes * 60
        self.base_rate = base_rate
        self.pattern = pattern
        self.pattern_config = PATTERN_CONFIGS[pattern]
        self.endpoint = endpoint
        self.stats = SimulationStats()
        self.console = Console()
        self.images: list[Path] = []
        self.running = True
        self.current_intensity = 1.0

    def load_images(self) -> None:
        """Load images from the images directory."""
        self.images = list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        if not self.images:
            self.console.print(f"[red]No images found in {self.images_dir}[/red]")
            sys.exit(1)
        self.console.print(f"[cyan]Loaded {len(self.images)} images for simulation[/cyan]")

    def get_endpoints(self) -> list[str]:
        """Get list of endpoints to target."""
        if self.endpoint == "all":
            return ENDPOINTS.copy()
        return [self.endpoint]

    def get_current_intensity(self, elapsed: float) -> float:
        """Calculate current intensity multiplier based on pattern and elapsed time.

        Returns a multiplier (0.3 to 1.7) that adjusts the base request rate.
        """
        progress = elapsed / self.duration_seconds

        if self.pattern == IntensityPattern.CONSTANT:
            return 1.0

        elif self.pattern == IntensityPattern.SINE:
            cycles = 3
            return 1.0 + 0.5 * math.sin(2 * math.pi * cycles * progress)

        elif self.pattern == IntensityPattern.RANDOM:
            if random.random() < 0.1:
                return random.uniform(0.3, 1.7)
            return self.current_intensity + random.uniform(-0.1, 0.1)

        return 1.0

    def calculate_delay(self, intensity: float) -> float:
        """Convert intensity to delay between requests.

        Higher intensity = shorter delay = more requests.
        """
        base_delay = 60.0 / self.base_rate
        adjusted_delay = base_delay / max(intensity, 0.1)
        jitter = random.uniform(-0.1, 0.1) * adjusted_delay
        return max(0.1, adjusted_delay + jitter)

    async def send_request(self, client: httpx.AsyncClient, endpoint: str) -> RequestResult:
        """Send a single request to an endpoint."""
        image = random.choice(self.images)
        url = f"{self.base_url}/predict/{endpoint}"

        start = time.perf_counter()
        try:
            with open(image, "rb") as f:
                files = {"file": (image.name, f, "image/jpeg")}
                response = await client.post(url, files=files)

            latency = time.perf_counter() - start
            success = response.status_code == 200

            return RequestResult(
                endpoint=endpoint,
                status_code=response.status_code,
                latency=latency,
                success=success,
                timestamp=time.time(),
                error=None if success else f"HTTP {response.status_code}",
            )
        except httpx.TimeoutException:
            return RequestResult(
                endpoint=endpoint,
                status_code=0,
                latency=time.perf_counter() - start,
                success=False,
                timestamp=time.time(),
                error="TIMEOUT",
            )
        except httpx.ConnectError:
            return RequestResult(
                endpoint=endpoint,
                status_code=0,
                latency=time.perf_counter() - start,
                success=False,
                timestamp=time.time(),
                error="CONNECTION_ERROR",
            )
        except Exception as e:
            return RequestResult(
                endpoint=endpoint,
                status_code=0,
                latency=time.perf_counter() - start,
                success=False,
                timestamp=time.time(),
                error=str(type(e).__name__),
            )

    def create_status_display(self) -> Table:
        """Create the live status display."""
        elapsed = self.stats.elapsed
        remaining = max(0, self.duration_seconds - elapsed)
        progress_pct = min(100, (elapsed / self.duration_seconds) * 100)

        table = Table(title="SIMULATION STATUS", expand=True)
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Value", style="green", width=15)
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Value", style="green", width=15)

        progress_bar = self._create_progress_bar(progress_pct)

        table.add_row(
            "Progress",
            progress_bar,
            "Time Remaining",
            f"{remaining:.0f}s",
        )
        table.add_row(
            "Elapsed",
            f"{elapsed:.0f}s / {self.duration_seconds:.0f}s",
            "Current Intensity",
            f"[{self._intensity_color(self.current_intensity)}]{self.current_intensity:.2f}x[/]",
        )
        table.add_row(
            "Requests Sent",
            str(self.stats.total),
            "Current RPM",
            f"{self.stats.rpm:.1f}",
        )
        table.add_row(
            "Successful",
            f"[green]{self.stats.successes}[/green]",
            "Failed",
            f"[red]{self.stats.failures}[/red]",
        )
        table.add_row(
            "Success Rate",
            f"[{'green' if self.stats.success_rate >= 95 else 'yellow' if self.stats.success_rate >= 80 else 'red'}]{self.stats.success_rate:.1f}%[/]",
            "Avg Latency",
            f"{statistics.mean(self.stats.latencies()) * 1000:.0f}ms" if self.stats.latencies() else "N/A",
        )

        return table

    def _create_progress_bar(self, pct: float) -> str:
        """Create a text-based progress bar."""
        width = 10
        filled = int(width * pct / 100)
        bar = "█" * filled + "░" * (width - filled)
        return f"{bar} {pct:.0f}%"

    def _intensity_color(self, intensity: float) -> str:
        """Get color based on intensity level."""
        if intensity < 0.6:
            return "blue"
        elif intensity < 1.0:
            return "green"
        elif intensity < 1.3:
            return "yellow"
        else:
            return "red"

    async def run_simulation(self) -> None:
        """Run the usage simulation."""
        self.load_images()

        self.console.print(BANNER, style="bold cyan")
        self.console.print()

        config_panel = Panel(
            f"[bold {self.pattern_config.color}]{self.pattern_config.name}[/]\n\n"
            f"{self.pattern_config.description}\n\n"
            f"Duration: {self.duration_seconds / 60:.1f} minutes | "
            f"Base Rate: {self.base_rate:.0f} RPM | "
            f"Endpoint(s): {self.endpoint}",
            title="SIMULATION CONFIGURATION",
            border_style=self.pattern_config.color,
        )
        self.console.print(config_panel)
        self.console.print()

        endpoints = self.get_endpoints()
        target_text = ", ".join(f"[cyan]{e}[/cyan]" for e in endpoints)
        self.console.print(f"[bold]Target Endpoints:[/bold] {target_text}")
        self.console.print()

        self.console.print("[bold yellow]Starting simulation...[/bold yellow]")
        self.console.print()

        self.stats.start_time = time.perf_counter()
        endpoint_index = 0

        async with httpx.AsyncClient(timeout=30.0) as client:
            with Live(self.create_status_display(), console=self.console, refresh_per_second=2) as live:
                while self.running and self.stats.elapsed < self.duration_seconds:
                    elapsed = self.stats.elapsed

                    self.current_intensity = self.get_current_intensity(elapsed)
                    self.current_intensity = max(0.3, min(1.7, self.current_intensity))
                    self.stats.record_intensity(elapsed, self.current_intensity)

                    endpoint = endpoints[endpoint_index % len(endpoints)]
                    endpoint_index += 1

                    result = await self.send_request(client, endpoint)
                    self.stats.add(result)

                    live.update(self.create_status_display())

                    delay = self.calculate_delay(self.current_intensity)
                    await asyncio.sleep(delay)

        self.console.print()
        self.print_summary()

    def print_summary(self) -> None:
        """Print the final simulation summary."""
        self.console.print()

        completion_pct = min(100, (self.stats.elapsed / self.duration_seconds) * 100)

        if completion_pct >= 100:
            result_banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                      S I M U L A T I O N   C O M P L E T E                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
            self.console.print(result_banner, style="bold green")
        else:
            result_banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                      S I M U L A T I O N   S T O P P E D                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
            self.console.print(result_banner, style="bold yellow")

        summary_table = Table(title="SIMULATION SUMMARY", expand=True)
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="white")

        summary_table.add_row("Total Duration", f"{self.stats.elapsed:.1f}s ({self.stats.elapsed / 60:.1f} min)")
        summary_table.add_row("Completion", f"{completion_pct:.0f}%")
        summary_table.add_row("Pattern", self.pattern_config.name)
        summary_table.add_row("Avg Intensity", f"{self.stats.avg_intensity():.2f}x")
        summary_table.add_row("", "")
        summary_table.add_row("Total Requests", str(self.stats.total))
        summary_table.add_row("Successful", f"[green]{self.stats.successes}[/green]")
        summary_table.add_row("Failed", f"[red]{self.stats.failures}[/red]")
        summary_table.add_row("Success Rate", f"{self.stats.success_rate:.1f}%")
        summary_table.add_row("Average RPM", f"{self.stats.rpm:.1f}")

        if self.stats.latencies():
            summary_table.add_row("", "")
            summary_table.add_row("Min Latency", f"{min(self.stats.latencies()) * 1000:.0f}ms")
            summary_table.add_row("Max Latency", f"{max(self.stats.latencies()) * 1000:.0f}ms")
            summary_table.add_row("Avg Latency", f"{statistics.mean(self.stats.latencies()) * 1000:.0f}ms")
            summary_table.add_row("P95 Latency", f"{self.stats.percentile(95) * 1000:.0f}ms")

        self.console.print(summary_table)
        self.console.print()

        endpoint_counts = self.stats.endpoint_counts()
        if endpoint_counts:
            endpoint_table = Table(title="REQUESTS BY ENDPOINT", expand=True)
            endpoint_table.add_column("Endpoint", style="cyan")
            endpoint_table.add_column("Requests", style="white")
            endpoint_table.add_column("Percentage", style="green")

            for ep, count in sorted(endpoint_counts.items()):
                pct = (count / self.stats.total * 100) if self.stats.total > 0 else 0
                endpoint_table.add_row(ep.upper(), str(count), f"{pct:.1f}%")

            self.console.print(endpoint_table)
            self.console.print()

        errors = self.stats.error_breakdown()
        if errors:
            error_table = Table(title="ERROR BREAKDOWN", expand=True)
            error_table.add_column("Error Type", style="red")
            error_table.add_column("Count", style="white")

            for error, count in sorted(errors.items(), key=lambda x: -x[1]):
                error_table.add_row(error, str(count))

            self.console.print(error_table)
            self.console.print()

        self.console.print("[dim]Simulation complete.[/dim]")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Vision API Usage Simulator - Realistic usage patterns",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Intensity Patterns:
  constant  Steady rate throughout (default)
  sine      Smooth oscillation between 0.5x and 1.5x base rate
  random    Random fluctuations around the base rate

Examples:
  %(prog)s --duration 5
  %(prog)s --duration 10 --pattern sine --base-rate 30
  %(prog)s --duration 15 --pattern random --endpoint detection
        """,
    )

    parser.add_argument(
        "--duration",
        type=float,
        required=True,
        help="Duration of the simulation in minutes",
    )

    parser.add_argument(
        "--base-rate",
        type=float,
        default=30.0,
        help="Base requests per minute (default: 30)",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        choices=["constant", "sine", "random"],
        default="constant",
        help="Intensity pattern (default: constant)",
    )

    parser.add_argument(
        "--endpoint",
        type=str,
        choices=["all", "classification", "detection", "segmentation"],
        default="all",
        help="Target endpoint(s) (default: all)",
    )

    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1",
        help="API base URL (default: http://127.0.0.1)",
    )

    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Path to images directory (default: example_images/)",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    script_dir = Path(__file__).parent
    repo_root = script_dir.parent

    if args.images_dir:
        images_dir = Path(args.images_dir)
    else:
        images_dir = repo_root / "example_images"

    if not images_dir.exists():
        console = Console()
        console.print(f"[red]Images directory not found: {images_dir}[/red]")
        console.print("[yellow]Make sure example_images/ exists with some .jpg or .png files[/yellow]")
        sys.exit(1)

    pattern = IntensityPattern(args.pattern)

    simulator = UsageSimulator(
        base_url=args.base_url,
        images_dir=images_dir,
        duration_minutes=args.duration,
        base_rate=args.base_rate,
        pattern=pattern,
        endpoint=args.endpoint,
    )

    try:
        asyncio.run(simulator.run_simulation())
    except KeyboardInterrupt:
        console = Console()
        console.print("\n[yellow]Simulation interrupted by user[/yellow]")
        simulator.print_summary()
        sys.exit(0)


if __name__ == "__main__":
    main()

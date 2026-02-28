#!/usr/bin/env python3
"""Vision API Load Tester - Performance Suite.

A feature-rich load testing tool for the Vision API with configurable intensity
levels and rich terminal output. This script sends concurrent HTTP requests to
the Vision API endpoints and collects performance metrics including latency
percentiles, throughput, and error rates.

Requirements:
    - Python 3.10+
    - Dependencies: httpx, rich (install via: pip install -r requirements.txt)
    - Running Vision API server (default: http://127.0.0.1)
    - Test images in example_images/ directory (or specify with --images-dir)

Arguments:
    --mode {quick,standard,stress}
        Test intensity level (default: quick)
        - quick:    Light load for baseline checks (2 workers, 30 requests, 0.5s delay)
        - standard: Moderate sustained throughput (10 workers, 200 requests, 0.1s delay)
        - stress:   Maximum load stress test (20 workers, 500 requests, 0.1s delay)

    --endpoint {all,classification,detection,segmentation}
        Target API endpoint(s) to test (default: all)
        - all:           Distribute requests across all three endpoints
        - classification: Test only /predict/classification
        - detection:      Test only /predict/detection
        - segmentation:   Test only /predict/segmentation

    --duration SECONDS
        Override the test duration in seconds. When specified, the test runs
        for the given time rather than a fixed number of requests.

    --base-url URL
        API base URL (default: http://127.0.0.1)
        Use this to point to a different server or port.

    --images-dir PATH
        Path to directory containing test images (default: ../example_images/)
        The directory should contain .jpg or .png files to use as request payloads.

Usage Examples:
    # Quick smoke test against all endpoints
    ./performance_tests.py --mode quick

    # Standard load test targeting only detection endpoint
    ./performance_tests.py --mode standard --endpoint detection

    # Stress test with custom duration
    ./performance_tests.py --mode stress --duration 60

    # Test against a specific server with custom images
    ./performance_tests.py --mode standard --base-url http://localhost:8080 --images-dir ./my_images

    # Run from repository root
    python api_usage_simulation/performance_tests.py --mode quick

Output:
    The script displays real-time statistics during the test and produces a
    final report including:
    - Request success/failure counts and error rate
    - Throughput (requests per second)
    - Latency statistics (min, max, avg, P95, P99)
    - Per-endpoint performance breakdown
    - Error breakdown by type (if any failures occurred)
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn
from rich.table import Table
from rich.text import Text

BANNER = r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   ██╗   ██╗██╗███████╗██╗ ██████╗ ███╗   ██╗     █████╗ ██████╗ ██╗          ║
║   ██║   ██║██║██╔════╝██║██╔═══██╗████╗  ██║    ██╔══██╗██╔══██╗██║          ║
║   ██║   ██║██║███████╗██║██║   ██║██╔██╗ ██║    ███████║██████╔╝██║          ║
║   ╚██╗ ██╔╝██║╚════██║██║██║   ██║██║╚██╗██║    ██╔══██║██╔═══╝ ██║          ║
║    ╚████╔╝ ██║███████║██║╚██████╔╝██║ ╚████║    ██║  ██║██║     ██║          ║
║     ╚═══╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝    ╚═╝  ╚═╝╚═╝     ╚═╝          ║
║                                                                              ║
║                     P E R F O R M A N C E   S U I T E                        ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

ENDPOINTS = ["classification", "detection", "segmentation"]

EndpointType = Literal["classification", "detection", "segmentation", "all"]
ModeType = Literal["quick", "standard", "stress"]


@dataclass
class ModeConfig:
    """Configuration for a test intensity level."""

    name: str
    workers: int
    delay: float
    total_requests: int
    description: str
    color: str


MODES: dict[ModeType, ModeConfig] = {
    "quick": ModeConfig(
        name="QUICK",
        workers=2,
        delay=0.1,
        total_requests=30,
        description="Light load - baseline performance check",
        color="green",
    ),
    "standard": ModeConfig(
        name="STANDARD",
        workers=10,
        delay=0.1,
        total_requests=200,
        description="Moderate load - sustained throughput test",
        color="yellow",
    ),
    "stress": ModeConfig(
        name="STRESS",
        workers=20,
        delay=0.1,
        total_requests=500,
        description="High load - stress test at maximum throughput",
        color="red",
    ),
}


@dataclass
class RequestResult:
    """Result of a single request."""

    endpoint: str
    status_code: int
    latency: float
    success: bool
    error: str | None = None


@dataclass
class StatsCollector:
    """Thread-safe statistics collector."""

    results: list[RequestResult] = field(default_factory=list)
    start_time: float = field(default_factory=time.perf_counter)

    def add(self, result: RequestResult) -> None:
        self.results.append(result)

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
    def error_rate(self) -> float:
        if not self.results:
            return 0.0
        return self.failures / len(self.results) * 100

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start_time

    @property
    def rps(self) -> float:
        if self.elapsed == 0:
            return 0.0
        return self.total / self.elapsed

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

    def stats_for_endpoint(self, endpoint: str) -> dict:
        lats = self.latencies(endpoint)
        if not lats:
            return {"count": 0, "min": 0, "max": 0, "avg": 0, "p95": 0, "p99": 0}
        return {
            "count": len(lats),
            "min": min(lats),
            "max": max(lats),
            "avg": statistics.mean(lats),
            "p95": self.percentile(95, endpoint),
            "p99": self.percentile(99, endpoint),
        }

    def error_breakdown(self) -> dict[str, int]:
        errors: dict[str, int] = {}
        for r in self.results:
            if not r.success and r.error:
                errors[r.error] = errors.get(r.error, 0) + 1
        return errors


class LoadTestRunner:
    """The main load test orchestrator."""

    def __init__(
        self,
        base_url: str,
        images_dir: Path,
        mode: ModeType,
        endpoint: EndpointType,
        duration: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.images_dir = images_dir
        self.mode_config = MODES[mode]
        self.endpoint = endpoint
        self.duration = duration
        self.stats = StatsCollector()
        self.console = Console()
        self.images: list[Path] = []
        self.running = True
        self.progress: Progress | None = None
        self.task_ids: dict[str, TaskID] = {}

    def load_images(self) -> None:
        """Load images from the images directory."""
        self.images = list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        if not self.images:
            self.console.print(f"[red]No images found in {self.images_dir}[/red]")
            sys.exit(1)
        self.console.print(f"[cyan]Loaded {len(self.images)} images as test data[/cyan]")

    def get_endpoints(self) -> list[str]:
        """Get list of endpoints to target."""
        if self.endpoint == "all":
            return ENDPOINTS.copy()
        return [self.endpoint]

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
                error=None if success else f"HTTP {response.status_code}",
            )
        except httpx.TimeoutException:
            return RequestResult(
                endpoint=endpoint,
                status_code=0,
                latency=time.perf_counter() - start,
                success=False,
                error="TIMEOUT",
            )
        except httpx.ConnectError:
            return RequestResult(
                endpoint=endpoint,
                status_code=0,
                latency=time.perf_counter() - start,
                success=False,
                error="CONNECTION_ERROR",
            )
        except Exception as e:
            return RequestResult(
                endpoint=endpoint,
                status_code=0,
                latency=time.perf_counter() - start,
                success=False,
                error=str(type(e).__name__),
            )

    async def worker(self, client: httpx.AsyncClient, worker_id: int) -> None:
        """Worker that fires requests until stopped."""
        endpoints = self.get_endpoints()
        request_count = 0
        max_requests = self.mode_config.total_requests // self.mode_config.workers

        while self.running and request_count < max_requests:
            endpoint = endpoints[request_count % len(endpoints)]
            result = await self.send_request(client, endpoint)
            self.stats.add(result)

            if self.progress and endpoint in self.task_ids:
                self.progress.advance(self.task_ids[endpoint])

            if self.mode_config.delay > 0:
                await asyncio.sleep(self.mode_config.delay)

            request_count += 1

    def create_live_display(self) -> Table:
        """Create the live statistics display."""
        table = Table(title="TEST STATUS", expand=True)
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Value", style="green", width=15)
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Value", style="green", width=15)

        table.add_row(
            "Requests Sent",
            str(self.stats.total),
            "Successful",
            f"[green]{self.stats.successes}[/green]",
        )
        table.add_row(
            "Failed",
            f"[red]{self.stats.failures}[/red]",
            "Error Rate",
            f"[{'red' if self.stats.error_rate > 5 else 'green'}]{self.stats.error_rate:.1f}%[/]",
        )
        table.add_row(
            "Elapsed Time",
            f"{self.stats.elapsed:.1f}s",
            "Requests/sec",
            f"{self.stats.rps:.1f}",
        )

        if self.stats.latencies():
            table.add_row(
                "Avg Latency",
                f"{statistics.mean(self.stats.latencies()) * 1000:.0f}ms",
                "P95 Latency",
                f"{self.stats.percentile(95) * 1000:.0f}ms",
            )

        return table

    def create_progress_display(self) -> Progress:
        """Create progress bars for each endpoint."""
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("({task.completed}/{task.total})"),
        )
        return progress

    async def run_test(self) -> None:
        """Run the load test."""
        self.load_images()

        self.console.print(BANNER, style="bold cyan")
        self.console.print()

        mode_panel = Panel(
            f"[bold {self.mode_config.color}]{self.mode_config.name}[/]\n\n"
            f"{self.mode_config.description}\n\n"
            f"Workers: {self.mode_config.workers} | "
            f"Delay: {self.mode_config.delay}s | "
            f"Total Requests: {self.mode_config.total_requests}",
            title="TEST CONFIGURATION",
            border_style=self.mode_config.color,
        )
        self.console.print(mode_panel)
        self.console.print()

        endpoints = self.get_endpoints()
        target_text = ", ".join(f"[cyan]{e}[/cyan]" for e in endpoints)
        self.console.print(f"[bold]Target Endpoints:[/bold] {target_text}")
        self.console.print()

        self.console.print("[bold yellow]Starting test sequence...[/bold yellow]")
        self.console.print()

        self.progress = self.create_progress_display()
        requests_per_endpoint = self.mode_config.total_requests // len(endpoints)
        for endpoint in endpoints:
            self.task_ids[endpoint] = self.progress.add_task(
                f"[{MODES[self.mode_config.name.lower()].color if self.mode_config.name.lower() in MODES else 'white'}]{endpoint.upper()}",
                total=requests_per_endpoint,
            )

        self.stats.start_time = time.perf_counter()

        async with httpx.AsyncClient(timeout=30.0) as client:
            with Live(self.create_live_display(), console=self.console, refresh_per_second=4) as live:
                workers = [
                    asyncio.create_task(self.worker(client, i))
                    for i in range(self.mode_config.workers)
                ]

                while not all(w.done() for w in workers):
                    await asyncio.sleep(0.25)
                    live.update(self.create_live_display())

                await asyncio.gather(*workers)

        self.console.print()
        self.print_report()

    def print_report(self) -> None:
        """Print the final test report."""
        self.console.print()
        passed = self.stats.error_rate < 5

        if passed:
            result_banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                              P A S S E D                                     ║
║                    Error rate within acceptable threshold                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
            self.console.print(result_banner, style="bold green")
        else:
            result_banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                              F A I L E D                                     ║
║                    Error rate exceeded acceptable threshold                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
            self.console.print(result_banner, style="bold red")

        summary_table = Table(title="TEST SUMMARY", expand=True)
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="white")

        summary_table.add_row("Total Requests", str(self.stats.total))
        summary_table.add_row("Successful", f"[green]{self.stats.successes}[/green]")
        summary_table.add_row("Failed", f"[red]{self.stats.failures}[/red]")
        summary_table.add_row("Error Rate", f"{self.stats.error_rate:.2f}%")
        summary_table.add_row("Total Duration", f"{self.stats.elapsed:.2f}s")
        summary_table.add_row("Requests/Second", f"{self.stats.rps:.2f}")

        if self.stats.latencies():
            summary_table.add_row("Min Latency", f"{min(self.stats.latencies()) * 1000:.0f}ms")
            summary_table.add_row("Max Latency", f"{max(self.stats.latencies()) * 1000:.0f}ms")
            summary_table.add_row("Avg Latency", f"{statistics.mean(self.stats.latencies()) * 1000:.0f}ms")
            summary_table.add_row("P95 Latency", f"{self.stats.percentile(95) * 1000:.0f}ms")
            summary_table.add_row("P99 Latency", f"{self.stats.percentile(99) * 1000:.0f}ms")

        self.console.print(summary_table)
        self.console.print()

        endpoints = self.get_endpoints()
        leaderboard = Table(title="ENDPOINT PERFORMANCE (by avg latency)", expand=True)
        leaderboard.add_column("Rank", style="yellow", width=6)
        leaderboard.add_column("Endpoint", style="cyan")
        leaderboard.add_column("Requests", style="white")
        leaderboard.add_column("Avg Latency", style="green")
        leaderboard.add_column("P95 Latency", style="blue")
        leaderboard.add_column("P99 Latency", style="magenta")

        endpoint_stats = []
        for ep in endpoints:
            stats = self.stats.stats_for_endpoint(ep)
            if stats["count"] > 0:
                endpoint_stats.append((ep, stats))

        endpoint_stats.sort(key=lambda x: x[1]["avg"])

        medals = ["🥇", "🥈", "🥉"]
        for i, (ep, stats) in enumerate(endpoint_stats):
            medal = medals[i] if i < len(medals) else f"#{i + 1}"
            leaderboard.add_row(
                medal,
                ep.upper(),
                str(stats["count"]),
                f"{stats['avg'] * 1000:.0f}ms",
                f"{stats['p95'] * 1000:.0f}ms",
                f"{stats['p99'] * 1000:.0f}ms",
            )

        self.console.print(leaderboard)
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

        self.console.print("[dim]Test complete.[/dim]")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Vision API Load Tester - Performance Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Test Modes:
  quick     Light load - 2 workers, 30 requests, 0.5s delay
  standard  Moderate load - 10 workers, 200 requests, 0.1s delay  
  stress    High load - 20 workers, 500 requests, 0.1s delay

Examples:
  %(prog)s --mode quick
  %(prog)s --mode standard --endpoint detection
  %(prog)s --mode stress --duration 60
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["quick", "standard", "stress"],
        default="quick",
        help="Test intensity (default: quick)",
    )

    parser.add_argument(
        "--endpoint",
        type=str,
        choices=["all", "classification", "detection", "segmentation"],
        default="all",
        help="Target endpoint(s) (default: all)",
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Override duration in seconds (optional)",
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

    runner = LoadTestRunner(
        base_url=args.base_url,
        images_dir=images_dir,
        mode=args.mode,
        endpoint=args.endpoint,
        duration=args.duration,
    )

    try:
        asyncio.run(runner.run_test())
    except KeyboardInterrupt:
        console = Console()
        console.print("\n[yellow]Test interrupted by user[/yellow]")
        runner.print_report()
        sys.exit(0)


if __name__ == "__main__":
    main()

"""CLI entry point for clearcut."""

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.logging import RichHandler

from clearcut.config import Config, load_config, merge_config_overrides
from clearcut.contact_sheet import generate_batch_review_sheet, generate_contact_sheet
from clearcut.discovery import discover_images
from clearcut.pipeline import Pipeline

app = typer.Typer(
    name="clearcut",
    help="Local background removal ensemble for macOS",
    add_completion=False,
)

console = Console()


def _setup_logging(verbose: bool = False):
    """Configure logging with rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


@app.command()
def run(
    input: str = typer.Option(..., "--input", "-i", help="Input folder or file path"),
    output: str = typer.Option(..., "--output", "-o", help="Output folder"),
    config_path: str = typer.Option(None, "--config", "-c", help="Config YAML path"),
    engines: str = typer.Option("rembg,bria", "--engines", "-e", help="Comma-separated engine names"),
    save_masks: bool = typer.Option(True, "--save-masks/--no-save-masks", help="Save mask PNGs"),
    save_runnerups: bool = typer.Option(True, "--save-runnerups/--no-save-runnerups", help="Save runner-up PNGs"),
    contact_sheets: bool = typer.Option(True, "--contact-sheets/--no-contact-sheets", help="Generate contact sheets for flagged images"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """Batch process a folder of images through the ensemble pipeline."""
    _setup_logging(verbose)
    console.print("[bold blue]ClearCut: Batch Background Removal[/bold blue]")

    # Load config
    config = load_config(config_path)
    merge_config_overrides(
        config,
        engines=engines,
        save_masks=save_masks,
        save_runnerups=save_runnerups,
    )

    output_dir = Path(output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover images
    input_paths = [Path(input).resolve()]
    images = discover_images(
        input_paths,
        extensions=config.input_extensions,
        recursive=config.recursive,
    )

    if not images:
        console.print("[yellow]No images found in input path.[/yellow]")
        raise typer.Exit(1)

    console.print(f"[green]Found {len(images)} image(s)[/green]")

    # Initialize pipeline
    pipeline = Pipeline(config, output_dir)
    engines_list = pipeline.initialize_engines()

    if not engines_list:
        console.print("[red]Error: No engines available![/red]")
        raise typer.Exit(1)

    engine_names = [e.name for e in engines_list]
    console.print(f"[green]Active engines: {', '.join(engine_names)}[/green]")

    # Process
    results = pipeline.process_batch(images)

    if not results:
        console.print("[yellow]No images were successfully processed.[/yellow]")
        raise typer.Exit(1)

    # Reports
    console.print("\n[bold]Generating reports...[/bold]")
    reports = pipeline.generate_reports()
    for report_name, report_path in reports.items():
        console.print(f"  {report_name}: {report_path}")

    # Contact sheets for flagged images
    if contact_sheets:
        flagged = []
        for result in results:
            if result.selection.needs_review or result.selection.low_confidence:
                engine_tuples = [
                    (er.engine_name, er.rgba_image, er.alpha_mask)
                    for er in result.engine_results
                ]
                flagged.append((
                    result.image_file.path.name,
                    result.prepared.image,
                    engine_tuples,
                    result.selection,
                ))

        if flagged:
            contact_dir = output_dir / "contact_sheets"
            contact_dir.mkdir(parents=True, exist_ok=True)

            # Individual sheets
            for img_name, original, engines, selection in flagged:
                sheet_path = contact_dir / f"review_{img_name}.png"
                generate_contact_sheet(
                    img_name, original, engines, selection, sheet_path
                )

            # Batch sheet
            batch_path = contact_dir / "review_batch.png"
            generate_batch_review_sheet(flagged, batch_path)

            console.print(f"\n[yellow]Flagged {len(flagged)} image(s) for review. Sheets saved in {contact_dir}[/yellow]")

    # Summary
    console.print(f"\n[bold green]Done! Processed {len(results)} image(s).[/bold green]")
    console.print(f"Output directory: {output_dir}")


@app.command()
def inspect(
    input: str = typer.Option(..., "--input", "-i", help="Single image path"),
    config_path: str = typer.Option(None, "--config", "-c", help="Config YAML path"),
    engines: str = typer.Option("rembg,bria", "--engines", "-e", help="Comma-separated engine names"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """Inspect a single image with all intermediates and contact sheet."""
    _setup_logging(verbose)
    console.print("[bold blue]ClearCut: Single Image Inspect[/bold blue]")

    config = load_config(config_path)
    merge_config_overrides(config, engines=engines)

    input_path = Path(input).resolve()
    if not input_path.exists():
        console.print(f"[red]File not found: {input_path}[/red]")
        raise typer.Exit(1)

    from clearcut.discovery import ImageFile

    image_file = ImageFile(
        path=input_path,
        extension=input_path.suffix.lower(),
        size_bytes=input_path.stat().st_size,
    )

    output_dir = input_path.parent / "bg_inspect"
    pipeline = Pipeline(config, output_dir)
    engines_list = pipeline.initialize_engines()

    if not engines_list:
        console.print("[red]Error: No engines available![/red]")
        raise typer.Exit(1)

    result = pipeline.process_image(image_file)
    if not result:
        console.print("[red]Processing failed.[/red]")
        raise typer.Exit(1)

    # Generate contact sheet
    engine_tuples = [
        (er.engine_name, er.rgba_image, er.alpha_mask)
        for er in result.engine_results
    ]
    sheet_path = output_dir / f"contact_{input_path.stem}.png"
    generate_contact_sheet(
        input_path.name, result.prepared.image, engine_tuples, result.selection, sheet_path
    )

    console.print(f"\n[bold green]Inspection complete.[/bold green]")
    console.print(f"Contact sheet: {sheet_path}")
    console.print(f"Winner: {result.selection.winner_engine} (score: {result.selection.winner_score:.1f})")
    for score in result.scores:
        console.print(f"  {score.engine_name}: {score.final_score:.1f}")


@app.command()
def benchmark(
    input: str = typer.Option(..., "--input", "-i", help="Input folder with curated images"),
    output: str = typer.Option(..., "--output", "-o", help="Output folder"),
    config_path: str = typer.Option(None, "--config", "-c", help="Config YAML path"),
    engines: str = typer.Option("rembg,bria", "--engines", "-e", help="Comma-separated engine names"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """Benchmark engine performance on a curated sample set."""
    _setup_logging(verbose)
    console.print("[bold blue]ClearCut: Benchmark Mode[/bold blue]")

    config = load_config(config_path)
    merge_config_overrides(config, engines=engines)

    output_dir = Path(output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = [Path(input).resolve()]
    images = discover_images(
        input_paths,
        extensions=config.input_extensions,
        recursive=config.recursive,
    )

    if not images:
        console.print("[yellow]No images found.[/yellow]")
        raise typer.Exit(1)

    console.print(f"[green]Benchmarking on {len(images)} image(s)[/green]")

    pipeline = Pipeline(config, output_dir)
    engines_list = pipeline.initialize_engines()

    if not engines_list:
        console.print("[red]Error: No engines available![/red]")
        raise typer.Exit(1)

    results = pipeline.process_batch(images)
    reports = pipeline.generate_reports()

    # Print benchmark summary
    console.print(f"\n[bold green]Benchmark complete. {len(results)} image(s) processed.[/bold green]")
    for report_name, report_path in reports.items():
        console.print(f"  {report_name}: {report_path}")

    # Print engine comparison
    from collections import defaultdict
    engine_scores: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for score in result.scores:
            engine_scores[score.engine_name].append(score.final_score)

    console.print("\n[bold]Engine Rankings:[/bold]")
    rankings = []
    for engine_name, scores in engine_scores.items():
        avg = sum(scores) / len(scores)
        rankings.append((engine_name, avg))
    rankings.sort(key=lambda x: x[1], reverse=True)

    for rank, (name, avg) in enumerate(rankings, 1):
        console.print(f"  {rank}. {name}: {avg:.1f} avg score")


def main():
    app()


if __name__ == "__main__":
    main()

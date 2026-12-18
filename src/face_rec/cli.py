"""Typer + Rich command-line interface for the modern face recognition system."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import get_settings
from .service import FaceRecognitionService, load_image_bgr

cli = typer.Typer(
    name="face-rec",
    help="Modern high-accuracy face recognition system (SCRFD + ArcFace ONNX + FAISS).",
    no_args_is_help=True,
)
console = Console()


def _build_service() -> FaceRecognitionService:
    from .detector_embedder import InsightFaceEngine

    settings = get_settings()
    engine = InsightFaceEngine(settings)
    return FaceRecognitionService(engine=engine, settings=settings)


@cli.command("enroll-dir")
def enroll_dir(
    directory: Optional[Path] = typer.Argument(
        None,
        help="Folder of reference images (defaults to Database_of_Images).",
    ),
    clear: bool = typer.Option(
        False,
        "--clear",
        help="Clear existing FAISS index before enrolling.",
    ),
) -> None:
    """Bulk-enroll all faces from a directory into the FAISS index."""
    settings = get_settings()
    target = directory or settings.database_dir
    console.print(f"[bold cyan]Enrolling faces from:[/] {target}")

    svc = _build_service()
    res = svc.enroll_directory(target, clear_existing=clear)

    console.print(
        f"[bold green]Done![/] Enrolled [bold]{res.enrolled_count}/{res.total_files}[/] images. "
        f"Total indexed: [bold]{svc.index.size}[/]"
    )
    if res.skipped_files:
        console.print("[yellow]Skipped:[/] " + ", ".join(res.skipped_files))


@cli.command("enroll")
def enroll_one(
    image: Path = typer.Argument(..., exists=True, help="Path to face image."),
    name: str = typer.Option(..., "--name", "-n", help="Identity name to assign."),
) -> None:
    """Enroll a single face image under a given identity name."""
    svc = _build_service()
    img = load_image_bgr(image)
    res = svc.enroll_image(img, name=name, source_image=image.name)
    if res.enrolled:
        console.print(f"[bold green]{res.message}[/]")
    else:
        console.print(f"[bold red]{res.message}[/]")
        raise typer.Exit(code=1)


@cli.command("recognize")
def recognize(
    image: Path = typer.Argument(..., exists=True, help="Path to query image."),
    threshold: Optional[float] = typer.Option(
        None,
        "--threshold",
        "-t",
        help="Cosine similarity threshold (default from config: 0.40).",
    ),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of top candidates to show."),
) -> None:
    """Recognize all faces in a query image against the FAISS index."""
    svc = _build_service()
    if svc.index.size == 0:
        console.print("[bold yellow]Index is empty.[/] Run `python main.py enroll-dir` first.")
        raise typer.Exit(code=1)

    img = load_image_bgr(image)
    resp = svc.recognize_image(img, threshold=threshold, top_k=top_k)
    console.print(
        f"Detected [bold]{resp.faces_detected}[/] face(s) in [cyan]{image.name}[/] "
        f"(threshold={resp.threshold:.2f})"
    )

    table = Table(title="Recognition Results")
    table.add_column("#", justify="right")
    table.add_column("Matched", justify="center")
    table.add_column("Identity", style="bold")
    table.add_column("Similarity", justify="right")
    table.add_column("Det Score", justify="right")
    table.add_column("Top Candidates")

    for idx, r in enumerate(resp.results, start=1):
        cand_str = ", ".join(f"{c.name} ({c.similarity:.3f})" for c in r.top_candidates)
        table.add_row(
            str(idx),
            "[green]YES[/]" if r.matched else "[red]NO[/]",
            r.identity or "Unknown",
            f"{r.similarity:.4f}" if r.similarity is not None else "-",
            f"{r.det_score:.3f}",
            cand_str or "-",
        )
    console.print(table)


@cli.command("list")
def list_identities() -> None:
    """List all enrolled identities in the FAISS index."""
    settings = get_settings()
    from .index import FaissFaceIndex

    idx = FaissFaceIndex(embedding_dim=settings.embedding_dim, index_dir=settings.index_dir)
    if idx.size == 0:
        console.print("[yellow]No identities enrolled yet.[/]")
        return

    table = Table(title=f"Enrolled Identities ({idx.size})")
    table.add_column("ID", justify="right")
    table.add_column("Name", style="bold cyan")
    table.add_column("Source Image")
    table.add_column("Det Score", justify="right")
    for rec in idx.records:
        table.add_row(str(rec.id), rec.name, rec.source_image or "-", f"{rec.det_score:.3f}")
    console.print(table)


@cli.command("delete")
def delete_identity(name: str = typer.Argument(..., help="Identity name to remove.")) -> None:
    """Delete all embeddings for a given identity name."""
    settings = get_settings()
    from .index import FaissFaceIndex

    idx = FaissFaceIndex(embedding_dim=settings.embedding_dim, index_dir=settings.index_dir)
    removed = idx.delete_by_name(name)
    if removed == 0:
        console.print(f"[yellow]Identity '{name}' not found.[/]")
        raise typer.Exit(code=1)
    idx.save()
    console.print(f"[green]Removed {removed} record(s) for '{name}'.[/]")


@cli.command("evaluate")
def evaluate(
    test_dir: Optional[Path] = typer.Argument(
        None,
        help="Path to test dataset (defaults to Test_database).",
    ),
    threshold: Optional[float] = typer.Option(
        None,
        "--threshold",
        "-t",
        help="Cosine similarity threshold (default: 0.40).",
    ),
) -> None:
    """Run quantitative evaluation on the test dataset."""
    settings = get_settings()
    target = test_dir or settings.test_dir
    svc = _build_service()
    if svc.index.size == 0:
        console.print("[yellow]Index is empty — auto-enrolling Database_of_Images first...[/]")
        svc.enroll_directory(settings.database_dir, clear_existing=True)

    report = svc.evaluate_directory(target, threshold=threshold)

    table = Table(title=f"Evaluation on {target.name} (threshold={report.threshold:.2f})")
    table.add_column("File")
    table.add_column("Expected")
    table.add_column("Predicted")
    table.add_column("Similarity", justify="right")
    table.add_column("Status")

    for s in report.samples:
        color = "green" if s.correct else "red"
        table.add_row(
            s.filename,
            s.expected_identity or "unknown",
            s.predicted_identity or "unknown",
            f"{s.similarity:.4f}" if s.similarity is not None else "-",
            f"[{color}]{s.status}[/]",
        )
    console.print(table)
    console.print(
        f"[bold]Summary:[/] Accuracy=[bold green]{report.accuracy*100:.2f}%[/] | "
        f"Precision=[bold]{report.precision*100:.2f}%[/] | "
        f"Recall=[bold]{report.recall*100:.2f}%[/] | "
        f"F1=[bold]{report.f1_score*100:.2f}%[/] "
        f"(TP={report.true_positives}, TN={report.true_negatives}, "
        f"FP={report.false_positives}, FN={report.false_negatives}, "
        f"NoFace={report.no_face_images})"
    )


@cli.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(5000, "--port", help="Bind port (default: 5000 for frontend)."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload."),
) -> None:
    """Start the Find 2 Gether FastAPI REST server."""
    import uvicorn

    console.print(f"[bold cyan]Starting Find 2 Gether API at http://{host}:{port}[/]")
    console.print(f"[dim]Interactive docs: http://{host}:{port}/docs[/]")
    uvicorn.run("find2gether.app:app", host=host, port=port, reload=reload)

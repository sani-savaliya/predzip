"""Command-line interface for predzip."""

from __future__ import annotations

import gzip
from pathlib import Path

import typer

from predzip.codec import DEFAULT_ORDER, compress, decompress

app = typer.Typer(
    add_completion=False,
    help="predzip - predictive lossless compression (LM-is-compression baseline).",
)


def _read(path: Path) -> bytes:
    if not path.exists():
        typer.secho(f"error: file not found: {path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    return path.read_bytes()


@app.command(name="compress")
def compress_cmd(
    file: Path = typer.Argument(..., help="Input file to compress."),
    output: Path = typer.Option(
        None, "-o", "--output", help="Output .pz file (default: <file>.pz)."
    ),
    order: int = typer.Option(
        DEFAULT_ORDER, "--order", help="Context-model order (0-4 typical)."
    ),
) -> None:
    """Compress a file to a .pz archive."""
    data = _read(file)
    out_path = output or file.with_suffix(file.suffix + ".pz")
    blob = compress(data, order=order)
    out_path.write_bytes(blob)
    ratio = len(blob) / len(data) if data else 0.0
    typer.secho(
        f"compressed {len(data)} -> {len(blob)} bytes "
        f"({ratio:.3f}x) -> {out_path}",
        fg=typer.colors.GREEN,
    )


@app.command(name="decompress")
def decompress_cmd(
    file: Path = typer.Argument(..., help="Input .pz file to decompress."),
    output: Path = typer.Option(
        ..., "-o", "--output", help="Output file for restored bytes."
    ),
) -> None:
    """Decompress a .pz archive back to the original bytes."""
    blob = _read(file)
    data = decompress(blob)
    output.write_bytes(data)
    typer.secho(
        f"decompressed {len(blob)} -> {len(data)} bytes -> {output}",
        fg=typer.colors.GREEN,
    )


@app.command()
def ratio(
    file: Path = typer.Argument(..., help="File to measure."),
    order: int = typer.Option(DEFAULT_ORDER, "--order", help="Context-model order."),
) -> None:
    """Compare predzip vs gzip on a file (and verify predzip is lossless)."""
    data = _read(file)
    original = len(data)

    blob = compress(data, order=order)
    restored = decompress(blob)
    lossless = restored == data
    pz_size = len(blob)
    gz_size = len(gzip.compress(data, compresslevel=9))

    def pct(n: int) -> str:
        if original == 0:
            return "n/a"
        return f"{100 * n / original:.1f}% of original"

    typer.echo(f"file:           {file}")
    typer.echo(f"original:       {original} bytes")
    typer.echo(f"predzip:        {pz_size} bytes  ({pct(pz_size)})")
    typer.echo(f"gzip -9:        {gz_size} bytes  ({pct(gz_size)})")
    if original:
        typer.echo(f"predzip/gzip:   {pz_size / gz_size:.3f}x")
    typer.secho(
        f"lossless round-trip: {'OK' if lossless else 'FAILED'}",
        fg=typer.colors.GREEN if lossless else typer.colors.RED,
    )
    if not lossless:
        raise typer.Exit(code=1)
    if original and pz_size > gz_size:
        typer.secho(
            "note: gzip wins here (expected on small or high-entropy/random data).",
            fg=typer.colors.YELLOW,
        )


if __name__ == "__main__":  # pragma: no cover
    app()

import os


def convert_pdf(pdf, artifacts, page_range=None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        artifacts_path=artifacts.resolve(strict=True),
        accelerator_options=AcceleratorOptions(device="cpu"),
        do_ocr=False,
        do_table_structure=False,
        enable_remote_services=False,
        layout_batch_size=1,
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )
    result = (
        converter.convert(pdf, page_range=tuple(page_range))
        if page_range
        else converter.convert(pdf)
    )
    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(f"Docling: {result.status}")
    if page_range and sorted(page.page_no for page in result.pages) != list(
        range(page_range[0], page_range[1] + 1)
    ):
        raise ValueError("Docling chưa đọc đủ dải trang gốc.")
    return result

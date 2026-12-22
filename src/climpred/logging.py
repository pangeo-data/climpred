import logging
from datetime import datetime


def log_hindcast_verify_header(metric, comparison, dim, alignment, reference) -> None:
    """Add header to the log for a `HindcastEnsemble.verify()` instance."""
    logging.info(
        f"`HindcastEnsemble.verify()` for metric {metric.name}, "
        f"comparison {comparison.name}, dim {dim}, alignment {alignment} and "
        f"reference {reference} at {str(datetime.now())}\n"
        f"++++++++++++++++++++++++++++++++++++++++++++++++"
    )


def log_hindcast_verify_inits_and_verifs(
    dim, lead, inits, verif_dates, reference=None
) -> None:
    """At each lead, log the inits and verification dates being used in computations."""
    if reference is None:
        reference = "initialized"
    lead_inits = inits[lead]
    lead_verifs = verif_dates[lead]
    # min/max have no identity on an empty lead, and the f-string is evaluated
    # even when logging is disabled.
    if lead_inits.size == 0 or lead_verifs.size == 0:
        logging.info(
            f"{reference} | lead: {str(lead).zfill(2)} | inits: none | verifs: none"
        )
        return
    logging.info(
        f"{reference} | lead: {str(lead).zfill(2)} | "
        # This is the init-sliced forecast, thus displaying actual
        # initializations.
        f"inits: {lead_inits.min().values}"
        f"-{lead_inits.max().values} | "
        # This is the verification window, thus displaying the
        # verification dates.
        f"verifs: {lead_verifs.min()}"
        f"-{lead_verifs.max()}"
    )
    init_output = [
        f"{i.year}-{str(i.month).zfill(2)}-{str(i.day).zfill(2)}"
        for i in lead_inits.values
    ]
    verif_output = [
        f"{i.year}-{str(i.month).zfill(2)}-{str(i.day).zfill(2)}"
        for i in lead_verifs.values
    ]
    logging.debug(f"\ninits: {init_output}" f"\nverifs: {verif_output}")

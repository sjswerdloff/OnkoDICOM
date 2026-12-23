"""What a stored imageFusion.json means for the registration metric.

Every install holds a copy of the shipped data/json/imageFusion.json in ~/.OnkoDICOM/data, made once and never
overwritten (Configuration.copy_data_folder). Until settings version 2 that copy said "mean_squares", which suits CT on
CT only. A file can't show whether its metric was chosen or merely copied, so a file without "settings_version" is
read as never having chosen one: its metric is "auto". Saving from the image fusion add-on writes the current version,
and from then on the stored metric is kept.
"""

# The metric setting that means "choose from the two images' modalities" (ImageFusion.default_metric).
AUTO_METRIC = "auto"

# Version 2: "metric" may be "auto", and a stored metric is a choice. Files without the field are version 1.
SETTINGS_VERSION = 2


def stored_metric(settings):
    """
    The metric a stored settings dict asks for: its "metric" if the file is version 2 or later, otherwise "auto".

    Args:
        settings (dict): the contents of imageFusion.json
    Return:
        str: "auto" or a platipy linear_registration metric name
    """
    if settings.get("settings_version", 1) < SETTINGS_VERSION:
        return AUTO_METRIC
    return settings.get("metric", AUTO_METRIC)

# Have reticulate fetch uv and Python once, before any page runs,
# and have matplotlib build its font cache.
#
# Pages declare their Python packages with reticulate::py_require(), and
# reticulate then builds the environment through uv, downloading uv itself on
# first use. On a fresh CI runner that first use lands in whichever page
# executes a Python chunk first. When that page has already loaded JuliaCall,
# the download fails ("SSL peer certificate or SSH remote key was not OK" from
# astral.sh) and the whole render stops with "Python bindings not loaded".
# Doing the download here, in a clean R process with no Julia loaded, makes
# the result the same whichever pages the freeze cache lets run.
#
# The first import of matplotlib's fonts on a computer can print a message
# that it is building its font cache, into the output of whichever chunk
# runs first. Importing them here sends that message to the render's log,
# and every page then finds the cache (dds#73, dds#143).
# This assumes pages resolve a matplotlib with the same font list version
# as this script does: the cache file is named by that version,
# so a page pinned to another one would build its own cache.
#
# Run as a Quarto `pre-render` script. A second run finds uv and the font cache
# and returns at once; a failure here stops the render, which is the point.
reticulate::py_require(c("numpy", "matplotlib"))
config <- reticulate::py_config()
cat("Python for the render:", config$python, "\n")
invisible(reticulate::import("matplotlib.font_manager"))

import logging

import forebay

logging.basicConfig(level=logging.INFO)
logging.getLogger("forebay.io").setLevel(logging.DEBUG)

forebay.log.set_level(forebay.log.Level.DEBUG)
forebay.log.set_sink(forebay.log.Logger())

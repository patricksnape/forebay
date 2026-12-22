import faulthandler
import os

import forebay

rank = int(os.environ.get("RANK", 0))
forebay.log.set_sink(forebay.log.File(f"data/forebay-{rank}.log"))
faulthandler.enable()
forebay.log.report_crashes()

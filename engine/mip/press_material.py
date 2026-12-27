"""An opt-in print finish for repeat clothing and diffuse skin colour."""

from . import press_chroma, press_costume, press_ensemble, press_garment, press_skin, press_spatial
from . import press_thread, press_trim

VERSION = 'moss-plus-1.8'


class Material(press_spatial.Spatial):
    version = VERSION
    modules = press_spatial.Spatial.modules + (
        press_chroma,
        press_garment,
        press_ensemble,
        press_costume,
        press_skin,
        press_thread,
        press_trim,
    )

    def __init__(self, root, skin, *, state=None):
        super().__init__(root)
        self.skin = skin
        self.state = state

    def _join(self, key, page, base, earlier, combined, stop):
        if key not in ('complexion', 'costume'):
            return super()._join(key, page, base, earlier, combined, stop)
        return press_chroma.protect_edges(page, earlier, combined, base, stop)

    def _extra(self, page, image, held, base, draft, stop):
        def complexion():
            trial, report = press_skin.apply(page, image, held, stop, draft=draft, skin=self.skin)
            if report['changed']:
                washed = press_chroma.protect_edges(page, image, trial, base, stop)
                if washed is not trial:
                    report['proposed'] = report['changed']
                    report['changed'] = int((washed != image).any(axis=2).sum())
                    if not report['changed']:
                        report['status'] = 'abstained'
                trial = washed
            return trial, report

        def costume():
            extra = {} if self.state is None else dict(state=self.state)
            return press_costume.apply(page, image, held, base, draft, stop, **extra)

        return (('complexion', complexion), ('costume', costume))

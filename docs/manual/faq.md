# FAQ
\page faq FAQ

## Why is the canvas blank?

Confirm the browser supports WebGPU and that you are serving over `http://localhost` or HTTPS (not a `file://` page for some setups). Check the developer console for adapter/device errors.

## Axes do not appear

Global XYZ axes are **off by default**. Call `setAxes(True)` (Python) or `viewer.setAxes(true)` (JS). Cell RGB axes are separate: `setCellAxes(True)`.

## Bonds show through atoms / depth looks wrong

Use a current build of the library. Atom impostors write corrected fragment depth for WebGPU `[0,1]` clip space.

## How does this relate to iRASPA-QT?

This is a TypeScript / WebGPU reimplementation of crystallographic viewing ideas from iRASPA-QT (impostor atoms, AO, HDR, histo-pyramid MC)—not an Emscripten port of the Qt app.

## License

MIT.

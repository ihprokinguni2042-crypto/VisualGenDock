import QtQuick
import QtQuick.Controls

Item {
    id: wallpaper

    required property QtObject colors
    property bool animated: true
    readonly property bool playing: animated && visible && Qt.application.state === Qt.ApplicationActive
    property int elapsedMs: 0
    readonly property int cycleMs: 14000
    readonly property real pulse: (1 - Math.cos(elapsedMs / cycleMs * 2 * Math.PI)) / 2
    objectName: "emptyWallpaper"
    clip: true

    Canvas {
        id: atmosphere
        width: 720
        height: 432

        transform: Scale {
            xScale: wallpaper.width / atmosphere.width
            yScale: wallpaper.height / atmosphere.height
        }

        onPaint: {
            const ctx = getContext("2d")
            const light = wallpaper.colors.light
            ctx.reset()
            ctx.clearRect(0, 0, width, height)
            ctx.beginPath()
            ctx.moveTo(12, 0)
            ctx.lineTo(708, 0)
            ctx.quadraticCurveTo(720, 0, 720, 12)
            ctx.lineTo(720, 420)
            ctx.quadraticCurveTo(720, 432, 708, 432)
            ctx.lineTo(12, 432)
            ctx.quadraticCurveTo(0, 432, 0, 420)
            ctx.lineTo(0, 12)
            ctx.quadraticCurveTo(0, 0, 12, 0)
            ctx.clip()

            const field = ctx.createLinearGradient(35, 432, 690, 20)
            field.addColorStop(0, light ? "#d6e7f4" : "#030c1c")
            field.addColorStop(0.52, light ? "#dbeaf6" : "#071b36")
            field.addColorStop(1, light ? "#a7c6e4" : "#123150")
            ctx.fillStyle = field
            ctx.fillRect(0, 0, width, height)

            const halo = ctx.createRadialGradient(525, 157, 0, 525, 157, 352)
            halo.addColorStop(0, light ? "rgba(235, 255, 255, 0.98)" : "rgba(26, 114, 183, 0.69)")
            halo.addColorStop(0.41, light ? "rgba(168, 224, 250, 0.69)" : "rgba(18, 82, 152, 0.42)")
            halo.addColorStop(1, "rgba(24, 64, 125, 0)")
            ctx.fillStyle = halo
            ctx.fillRect(0, 0, width, height)

            const blue = ctx.createRadialGradient(695, 277, 0, 695, 277, 258)
            blue.addColorStop(0, light ? "rgba(88, 142, 209, 0.61)" : "rgba(45, 91, 196, 0.46)")
            blue.addColorStop(1, "rgba(41, 87, 191, 0)")
            ctx.fillStyle = blue
            ctx.fillRect(0, 0, width, height)

            // The speckle uses a fixed seed, so painting and resizing preserve its position.
            let seed = 8531
            ctx.fillStyle = light ? "rgba(35, 80, 134, 0.09)" : "rgba(207, 235, 255, 0.13)"
            for (let dot = 0; dot < 2220; ++dot) {
                seed = (seed * 48271) % 2147483647
                const x = seed % 720
                seed = (seed * 48271) % 2147483647
                ctx.fillRect(x, seed % 432, 1, 1)
            }
        }
    }

    Canvas {
        id: ribbons
        x: -12 - wallpaper.pulse * 9
        y: -10 - wallpaper.pulse * 8
        width: 744
        height: 452
        opacity: 0.91

        transform: Scale {
            xScale: (wallpaper.width + 24) / ribbons.width
            yScale: (wallpaper.height + 20) / ribbons.height
        }

        function frontCurve(ctx, spread) {
            ctx.beginPath()
            ctx.moveTo(-30, 369 + spread * 0.9)
            ctx.bezierCurveTo(141, 447 + spread * 0.65, 248, 351 - spread * 0.91,
                              352, 242 - spread * 0.53)
            ctx.bezierCurveTo(450, 134 + spread * 0.9, 503, 89 + spread * 0.92,
                              576, 138 + spread * 0.79)
            ctx.bezierCurveTo(638, 180 + spread * 0.91, 694, 218 + spread * 0.9,
                              785, 45 + spread * 1.25)
        }

        function backCurve(ctx, spread) {
            ctx.beginPath()
            ctx.moveTo(-50, 217 + spread * 0.82)
            ctx.bezierCurveTo(100, 100 + spread * 1.2, 222, 338 + spread * 0.84,
                              364, 320 + spread * 0.33)
            ctx.bezierCurveTo(520, 306 + spread * 0.42, 569, 152 - spread * 0.44,
                              798, 271 - spread * 1.14)
        }

        onPaint: {
            const ctx = getContext("2d")
            const light = wallpaper.colors.light
            ctx.reset()
            ctx.clearRect(0, 0, width, height)

            const underlay = ctx.createLinearGradient(0, 0, width, height)
            underlay.addColorStop(0, "rgba(73, 148, 214, 0)")
            underlay.addColorStop(0.24, "rgba(73, 148, 214, 0.05)")
            underlay.addColorStop(0.56, light ? "rgba(41, 108, 177, 0.32)" : "rgba(67, 125, 240, 0.62)")
            underlay.addColorStop(0.85, light ? "rgba(59, 126, 196, 0.69)" : "rgba(101, 155, 255, 0.87)")
            underlay.addColorStop(1, "rgba(80, 131, 225, 0.15)")
            ctx.strokeStyle = underlay
            for (let line = -22; line < 22; ++line) {
                backCurve(ctx, line * 2.2)
                ctx.globalAlpha = 0.24 + 0.20 * (1 - Math.abs(line) / 22)
                ctx.lineWidth = line % 7 === 0 ? 1.15 : 0.6
                ctx.stroke()
            }

            const bands = ctx.createLinearGradient(20, 247, 720, 156)
            bands.addColorStop(0, "rgba(13, 80, 150, 0.03)")
            bands.addColorStop(0.35, light ? "rgba(39, 118, 188, 0.21)" : "rgba(51, 124, 214, 0.5)")
            bands.addColorStop(0.61, light ? "rgba(47, 142, 189, 0.81)" : "rgba(76, 222, 253, 0.90)")
            bands.addColorStop(0.78, light ? "rgba(253, 255, 255, 0.99)" : "rgba(224, 252, 255, 1)")
            bands.addColorStop(1, light ? "rgba(66, 142, 205, 0.62)" : "rgba(88, 187, 251, 0.85)")

            ctx.strokeStyle = bands
            for (let glow = 5; glow >= 1; --glow) {
                frontCurve(ctx, -5)
                ctx.lineWidth = 16 * glow
                ctx.globalAlpha = 0.024 + (5 - glow) * 0.011
                ctx.stroke()
            }
            for (let line = -34; line <= 34; ++line) {
                frontCurve(ctx, line * 2.06)
                ctx.globalAlpha = 0.39 + 0.44 * (1 - Math.abs(line) / 35)
                ctx.lineWidth = line % 11 === 0 ? 1.3 : 0.72
                ctx.stroke()
            }
            frontCurve(ctx, -5)
            ctx.globalAlpha = 0.91
            ctx.lineWidth = 1.8
            ctx.stroke()
        }
    }

    Canvas {
        id: glow
        x: wallpaper.width * (0.38 + wallpaper.pulse * 0.055)
        y: wallpaper.height * (0.06 + wallpaper.pulse * 0.024)
        width: 330
        height: 252
        opacity: 0.56 + wallpaper.pulse * 0.38

        onPaint: {
            const ctx = getContext("2d")
            ctx.reset()
            ctx.clearRect(0, 0, width, height)
            const light = wallpaper.colors.light
            const bloom = ctx.createRadialGradient(165, 126, 0, 165, 126, 126)
            bloom.addColorStop(0, light ? "rgba(254, 255, 255, 0.84)" : "rgba(126, 240, 255, 0.50)")
            bloom.addColorStop(0.28, light ? "rgba(224, 255, 255, 0.25)" : "rgba(75, 200, 254, 0.19)")
            bloom.addColorStop(1, "rgba(76, 192, 254, 0)")
            ctx.fillStyle = bloom
            ctx.fillRect(0, 0, width, height)
        }
    }

    Timer {
        interval: 42
        repeat: true
        running: wallpaper.playing
        onTriggered: wallpaper.elapsedMs = (wallpaper.elapsedMs + interval) % wallpaper.cycleMs
    }

    Connections {
        target: wallpaper.colors
        function onLightChanged() {
            atmosphere.requestPaint()
            ribbons.requestPaint()
            glow.requestPaint()
        }
    }

    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 134
        radius: 10
        gradient: Gradient {
            GradientStop { position: 0; color: wallpaper.colors.light ? "#00ecf6fb" : "#00030b18" }
            GradientStop { position: 1; color: wallpaper.colors.light ? "#edf5fb" : "#041020" }
        }
    }

    Column {
        anchors.left: parent.left
        anchors.bottom: parent.bottom
        anchors.margins: 24
        spacing: 5

        Row {
            spacing: 9
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: 14
                height: 2
                radius: 1
                color: wallpaper.colors.accent
            }
            Label {
                text: qsTr("Awaiting output")
                color: wallpaper.colors.text
                font.pixelSize: 22
                font.weight: Font.DemiBold
                font.letterSpacing: -0.45
            }
        }
        Label {
            text: qsTr("Generated images and videos appear here.")
            color: wallpaper.colors.secondary
            font.pixelSize: 13
        }
    }
}

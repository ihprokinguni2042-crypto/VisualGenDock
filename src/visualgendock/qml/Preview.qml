import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtMultimedia

Item {
    id: preview

    required property QtObject colors
    property var asset: null
    property bool showWallpaper: false
    property bool animateWallpaper: false
    readonly property bool isVideo: asset !== null && asset.media_kind === "video"
    implicitHeight: 344

    Rectangle {
        anchors.fill: parent
        color: colors.preview
        border.color: colors.border
        radius: 10
    }

    Loader {
        objectName: "wallpaperLoader"
        anchors.fill: parent
        anchors.margins: 1
        active: preview.showWallpaper && preview.visible && preview.asset === null
        sourceComponent: EmptyWallpaper {
            colors: preview.colors
            animated: preview.animateWallpaper
        }
    }

    Image {
        id: image
        anchors.fill: parent
        anchors.margins: 9
        visible: preview.asset !== null && !preview.isVideo
        source: visible ? preview.asset.url : ""
        fillMode: Image.PreserveAspectFit
        asynchronous: true
        sourceSize.width: Math.min(width * 2, 1600)
        sourceSize.height: Math.min(height * 2, 1600)
        Accessible.name: preview.asset ? preview.asset.file_name : ""
    }

    MediaPlayer {
        id: player
        source: preview.visible && preview.isVideo ? preview.asset.url : ""
        videoOutput: video
        audioOutput: AudioOutput {}
    }

    VideoOutput {
        id: video
        anchors.fill: parent
        anchors.margins: 9
        anchors.bottomMargin: 48
        visible: preview.isVideo
        fillMode: VideoOutput.PreserveAspectFit
    }

    ColumnLayout {
        anchors.centerIn: parent
        width: Math.max(100, Math.min(parent.width - 40, 420))
        spacing: 7
        visible: image.status === Image.Error || (
            preview.isVideo && player.error !== MediaPlayer.NoError
        )

        Label {
            Layout.alignment: Qt.AlignHCenter
            text: qsTr("Preview unavailable")
            font.pixelSize: 18
            font.weight: Font.DemiBold
            color: colors.text
        }
        Label {
            Layout.fillWidth: true
            text: preview.isVideo ? player.errorString : qsTr("The image file could not be read.")
            color: colors.secondary
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
        }
    }

    Label {
        anchors.centerIn: parent
        visible: preview.isVideo && player.error === MediaPlayer.NoError
                 && player.playbackState === MediaPlayer.StoppedState
        text: qsTr("Video ready")
        color: colors.secondary
    }

    RowLayout {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 9
        spacing: 10
        visible: preview.isVideo

        ActionButton {
            colors: preview.colors
            text: player.playbackState === MediaPlayer.PlayingState ? qsTr("Pause") : qsTr("Play")
            enabled: player.error === MediaPlayer.NoError
            onClicked: player.playbackState === MediaPlayer.PlayingState ? player.pause() : player.play()
        }
        Slider {
            Layout.fillWidth: true
            Accessible.name: qsTr("Playback position")
            enabled: player.seekable
            to: Math.max(player.duration, 1)
            value: player.position
            onMoved: player.position = value
        }
        Label {
            text: qsTr("%1 s").arg(Math.floor(player.position / 1000))
            color: colors.secondary
        }
    }
}

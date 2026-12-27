import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: gallery

    required property var workspace
    required property QtObject colors
    signal exportRequested(var asset)

    function openAsset(jobId) {
        const asset = workspace.assets.find(record => record.id === jobId)
        if (asset) {
            assetDialog.asset = asset
            assetDialog.open()
        }
    }

    Dialog {
        id: assetDialog

        property var asset: null
        anchors.centerIn: Overlay.overlay
        width: Math.min(gallery.width - 24, 930)
        modal: true
        closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside
        title: qsTr("Output preview")
        onClosed: asset = null

        contentItem: ColumnLayout {
            spacing: 12

            Preview {
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(480, gallery.height * 0.64)
                colors: gallery.colors
                asset: assetDialog.asset
            }
            Label {
                Layout.fillWidth: true
                text: assetDialog.asset ? assetDialog.asset.prompt || assetDialog.asset.file_name : ""
                textFormat: Text.PlainText
                color: gallery.colors.text
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
            }
            RowLayout {
                Layout.alignment: Qt.AlignRight
                ActionButton {
                    colors: gallery.colors
                    text: qsTr("Close")
                    onClicked: assetDialog.close()
                }
                PrimaryButton {
                    colors: gallery.colors
                    text: qsTr("Export")
                    enabled: assetDialog.asset !== null && !gallery.workspace.exporting
                    onClicked: gallery.exportRequested(assetDialog.asset)
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            Label {
                Layout.fillWidth: true
                text: qsTr("%1 output files").arg(gallery.workspace.assets.length)
                color: gallery.colors.secondary
            }
            ActionButton {
                colors: gallery.colors
                text: qsTr("Open output folder")
                onClicked: gallery.workspace.openOutputFolder()
            }
        }

        GridView {
            id: grid
            Layout.fillWidth: true
            Layout.fillHeight: true
            model: gallery.workspace.assets
            clip: true
            cellWidth: (width - 8) / Math.max(1, Math.floor((width - 8) / 250))
            cellHeight: 208
            ScrollBar.vertical: ScrollBar {}

            delegate: Button {
                id: tile
                required property var modelData
                width: grid.cellWidth - 10
                height: grid.cellHeight - 10
                padding: 9
                Accessible.name: qsTr("Preview %1").arg(modelData.file_name)
                onClicked: gallery.openAsset(modelData.id)

                background: Rectangle {
                    color: tile.hovered ? gallery.colors.selection : gallery.colors.surface
                    border.color: tile.activeFocus ? gallery.colors.accent : gallery.colors.border
                    radius: 10
                }

                contentItem: ColumnLayout {
                    spacing: 7
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: gallery.colors.preview
                        radius: 6

                        Image {
                            id: thumbnail
                            anchors.fill: parent
                            anchors.margins: 2
                            visible: tile.modelData.media_kind === "image"
                            source: visible ? tile.modelData.url : ""
                            sourceSize.width: Math.min(width * 2, 540)
                            sourceSize.height: 360
                            asynchronous: true
                            fillMode: Image.PreserveAspectFit
                        }
                        Label {
                            anchors.centerIn: parent
                            visible: !thumbnail.visible || thumbnail.status === Image.Error
                            text: thumbnail.visible ? qsTr("Image unavailable") : qsTr("▶   Video")
                            color: gallery.colors.accent
                            font.pixelSize: 16
                        }
                    }
                    Label {
                        Layout.fillWidth: true
                        text: tile.modelData.prompt || tile.modelData.file_name
                        textFormat: Text.PlainText
                        color: gallery.colors.text
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                    }
                    Label {
                        Layout.fillWidth: true
                        text: gallery.workspace.fileName(tile.modelData.model)
                        textFormat: Text.PlainText
                        color: gallery.colors.secondary
                        elide: Text.ElideMiddle
                    }
                }
            }

            Label {
                anchors.centerIn: parent
                visible: gallery.workspace.assets.length === 0
                text: qsTr("Generated outputs will be collected here.")
                color: gallery.colors.secondary
            }
        }
    }
}

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

ApplicationWindow {
    id: window

    readonly property var workspace: studioBackend
    property int page: 0
    readonly property var pages: [
        {name: qsTr("Studio"), glyph: "◈"},
        {name: qsTr("Library"), glyph: "▤"},
        {name: qsTr("Gallery"), glyph: "▧"},
        {name: qsTr("History"), glyph: "◷"},
        {name: qsTr("Settings"), glyph: "⚙"}
    ]
    readonly property bool compact: width < 920

    title: "VisualGenDock"
    width: 1410
    height: 910
    minimumWidth: 760
    minimumHeight: 630
    visible: true
    color: colors.canvas
    font.pixelSize: 13
    background: Rectangle {
        gradient: Gradient {
            GradientStop { position: 0; color: colors.canvasTop }
            GradientStop { position: 0.68; color: colors.canvas }
        }
    }

    palette.window: colors.canvas
    palette.windowText: colors.text
    palette.base: colors.field
    palette.alternateBase: colors.rail
    palette.text: colors.text
    palette.button: colors.surface
    palette.buttonText: colors.text
    palette.highlight: colors.accent
    palette.highlightedText: colors.accentInk
    palette.placeholderText: colors.secondary
    palette.mid: colors.border
    palette.brightText: colors.text
    palette.toolTipBase: colors.surface
    palette.toolTipText: colors.text

    Theme {
        id: colors
        light: window.workspace.theme === "light"
    }

    FolderDialog {
        id: modelFolder
        title: qsTr("Choose a local model folder")
        currentFolder: window.workspace.modelFolderUrl
        onAccepted: window.workspace.setModelRoot(selectedFolder)
    }
    FolderDialog {
        id: outputFolder
        title: qsTr("Choose an output folder")
        currentFolder: window.workspace.outputFolderUrl
        onAccepted: window.workspace.setOutputRoot(selectedFolder)
    }
    FileDialog {
        id: exportDialog
        property string assetId: ""

        title: qsTr("Export the generated file")
        fileMode: FileDialog.SaveFile
        options: FileDialog.DontConfirmOverwrite
        onAccepted: window.workspace.exportAsset(assetId, selectedFile)
    }

    function exportAsset(asset) {
        if (!asset)
            return
        exportDialog.assetId = asset.id
        exportDialog.defaultSuffix = asset.media_kind === "video" ? "mp4" : "png"
        exportDialog.nameFilters = asset.media_kind === "video" ?
                                   [qsTr("MP4 video (*.mp4)")] : [qsTr("PNG image (*.png)")]
        exportDialog.open()
    }

    function selectPage(index) {
        page = index
        if (page === 2)
            workspace.refreshGallery()
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: window.compact ? 68 : 187
            gradient: Gradient {
                GradientStop { position: 0; color: colors.railTop }
                GradientStop { position: 0.66; color: colors.rail }
            }

            Rectangle {
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.right: parent.right
                width: 1
                color: colors.border
            }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: window.compact ? 10 : 15
                spacing: 8

                RowLayout {
                    Layout.fillWidth: true
                    Layout.topMargin: 10
                    Layout.bottomMargin: 19
                    spacing: 9

                    Rectangle {
                        Layout.preferredWidth: 34
                        Layout.preferredHeight: 34
                        Layout.alignment: Qt.AlignVCenter
                        color: colors.selection
                        border.color: colors.sapphire
                        radius: 9
                        Rectangle {
                            anchors.centerIn: parent
                            width: 14
                            height: 14
                            color: "transparent"
                            border.color: colors.accent
                            radius: 3
                            rotation: 45
                        }
                        Rectangle {
                            anchors.centerIn: parent
                            width: 19
                            height: 2
                            radius: 1
                            color: colors.accent
                            rotation: -45
                        }
                    }
                    Label {
                        visible: !window.compact
                        text: "VisualGenDock"
                        color: colors.text
                        font.pixelSize: 16
                        font.weight: Font.DemiBold
                        font.letterSpacing: -0.45
                    }
                }

                Repeater {
                    model: window.pages
                    delegate: Button {
                        required property int index
                        required property var modelData

                        Layout.fillWidth: true
                        implicitHeight: 44
                        checkable: true
                        checked: window.page === index
                        onClicked: window.selectPage(index)
                        Accessible.name: modelData.name
                        ToolTip.text: modelData.name
                        ToolTip.visible: window.compact && hovered
                        ToolTip.delay: 400

                        background: Rectangle {
                            radius: 8
                            color: parent.checked ? colors.selection : parent.hovered ? colors.surface : "transparent"
                            border.color: parent.activeFocus ? colors.accent : "transparent"
                        }
                        contentItem: RowLayout {
                            spacing: 11
                            Label {
                                Layout.preferredWidth: 22
                                Layout.alignment: Qt.AlignVCenter | Qt.AlignHCenter
                                text: modelData.glyph
                                color: parent.parent.checked ? colors.accent : colors.secondary
                                horizontalAlignment: Text.AlignHCenter
                                font.pixelSize: 18
                            }
                            Label {
                                Layout.fillWidth: true
                                visible: !window.compact
                                text: modelData.name
                                color: colors.text
                                font.weight: window.page === index ? Font.DemiBold : Font.Normal
                            }
                        }
                    }
                }

                Item { Layout.fillHeight: true }

                Label {
                    visible: !window.compact
                    text: qsTr("Local generation")
                    color: colors.secondary
                    Layout.leftMargin: 6
                    Layout.bottomMargin: 6
                }
            }
        }

        ColumnLayout {
            Layout.fillHeight: true
            Layout.fillWidth: true
            Layout.margins: 24
            spacing: 16

            RowLayout {
                Layout.fillWidth: true
                Layout.bottomMargin: 1
                spacing: 12

                Label {
                    Layout.fillWidth: true
                    text: window.pages[window.page].name
                    font.pixelSize: 32
                    font.weight: Font.DemiBold
                    font.letterSpacing: -0.8
                    color: colors.text
                }
                Label {
                    visible: window.workspace.activeJobs.length > 0
                    text: qsTr("%1 active").arg(window.workspace.activeJobs.length)
                    color: colors.accent
                    font.weight: Font.DemiBold
                }
                ActionButton {
                    colors: colors
                    visible: window.page !== 0 && window.workspace.activeJobs.length > 0
                    text: qsTr("View queue")
                    onClicked: window.selectPage(0)
                }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: messageRow.implicitHeight + 12
                visible: window.workspace.notice.length > 0
                color: colors.surface
                border.color: window.workspace.noticeError ? colors.danger : colors.good
                radius: 8

                RowLayout {
                    id: messageRow
                    anchors.fill: parent
                    anchors.margins: 6
                    anchors.leftMargin: 12

                    Label {
                        Layout.fillWidth: true
                        text: window.workspace.notice
                        color: window.workspace.noticeError ? colors.danger : colors.good
                        textFormat: Text.PlainText
                        wrapMode: Text.WrapAnywhere
                        maximumLineCount: 3
                        elide: Text.ElideRight
                    }
                    ActionButton {
                        colors: colors
                        text: qsTr("Dismiss")
                        onClicked: window.workspace.dismissNotice()
                    }
                }
            }

            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: window.page

                StudioPage {
                    id: studio
                    workspace: window.workspace
                    colors: colors
                    onLibraryRequested: window.selectPage(1)
                    onExportRequested: asset => window.exportAsset(asset)
                }
                LibraryPage {
                    workspace: window.workspace
                    colors: colors
                    onFolderRequested: modelFolder.open()
                    onModelRequested: model => {
                        studio.selectModel(model.path, model.modes[0])
                        window.selectPage(0)
                    }
                }
                GalleryPage {
                    id: gallery
                    workspace: window.workspace
                    colors: colors
                    onExportRequested: asset => window.exportAsset(asset)
                }
                HistoryPage {
                    workspace: window.workspace
                    colors: colors
                    onPreviewRequested: jobId => {
                        window.selectPage(2)
                        gallery.openAsset(jobId)
                    }
                }
                SettingsPage {
                    workspace: window.workspace
                    colors: colors
                    onOutputFolderRequested: outputFolder.open()
                }
            }
        }
    }
}

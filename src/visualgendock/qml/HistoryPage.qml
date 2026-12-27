import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: historyPage

    required property var workspace
    required property QtObject colors
    signal previewRequested(string jobId)
    property string selection: ""
    readonly property var jobs: workspace.history.filter(record => {
        const term = query.text.trim().toLowerCase()
        const state = statusFilter.currentValue
        return (!state || record.status === state) &&
               [record.prompt, record.model, record.mode].join(" ").toLowerCase().includes(term)
    })

    function finishedLabel(when) {
        if (!when)
            return ""
        const date = new Date(when)
        return isNaN(date.getTime()) ? String(when) : Qt.formatDateTime(date, Qt.DefaultLocaleShortDate)
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            StudioField {
                colors: historyPage.colors
                id: query
                Layout.fillWidth: true
                placeholderText: qsTr("Search prompts or models")
                Accessible.name: qsTr("Search job history")
            }
            SelectField {
                colors: historyPage.colors
                id: statusFilter
                Accessible.name: qsTr("Filter job history")
                textRole: "label"
                valueRole: "key"
                model: [
                    {key: "", label: qsTr("All results")},
                    {key: "succeeded", label: qsTr("Completed")},
                    {key: "failed", label: qsTr("Failed")},
                    {key: "cancelled", label: qsTr("Cancelled")}
                ]
            }
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 8
            model: historyPage.jobs
            ScrollBar.vertical: ScrollBar {}

            delegate: Card {
                id: jobCard

                required property var modelData
                readonly property bool expanded: historyPage.selection === modelData.id
                readonly property bool hasAsset: historyPage.workspace.assets.some(asset => asset.id === modelData.id)
                width: ListView.view.width - 12
                padding: 12
                colors: historyPage.colors

                contentItem: ColumnLayout {
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 14

                        Label {
                            Layout.fillWidth: true
                            text: jobCard.modelData.prompt || historyPage.workspace.fileName(jobCard.modelData.model)
                            textFormat: Text.PlainText
                            color: historyPage.colors.text
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                        }
                        Label {
                            text: jobCard.modelData.status === "succeeded" ? qsTr("Completed") :
                                  jobCard.modelData.status === "cancelled" ? qsTr("Cancelled") : qsTr("Failed")
                            color: jobCard.modelData.status === "succeeded" ? historyPage.colors.good :
                                   jobCard.modelData.status === "failed" ? historyPage.colors.danger :
                                   historyPage.colors.secondary
                        }
                        ActionButton {
                            colors: historyPage.colors
                            text: jobCard.expanded ? qsTr("Hide details") : qsTr("Details")
                            onClicked: historyPage.selection = jobCard.expanded ? "" : jobCard.modelData.id
                        }
                        ActionButton {
                            colors: historyPage.colors
                            visible: jobCard.hasAsset
                            text: qsTr("Preview")
                            onClicked: historyPage.previewRequested(jobCard.modelData.id)
                        }
                    }

                    Label {
                        Layout.fillWidth: true
                        text: qsTr("%1 · %2").arg(jobCard.modelData.mode).arg(historyPage.finishedLabel(jobCard.modelData.finished_at))
                        textFormat: Text.PlainText
                        color: historyPage.colors.secondary
                        elide: Text.ElideRight
                    }

                    Label {
                        visible: jobCard.expanded && !!jobCard.modelData.prompt
                        Layout.fillWidth: true
                        text: jobCard.modelData.prompt || ""
                        textFormat: Text.PlainText
                        color: historyPage.colors.text
                        wrapMode: Text.Wrap
                    }
                    Label {
                        visible: jobCard.expanded
                        Layout.fillWidth: true
                        text: jobCard.modelData.model
                        textFormat: Text.PlainText
                        color: historyPage.colors.secondary
                        wrapMode: Text.WrapAnywhere
                    }
                    Label {
                        visible: jobCard.expanded && (jobCard.modelData.status === "failed" || jobCard.hasAsset)
                        Layout.fillWidth: true
                        text: jobCard.modelData.error || jobCard.modelData.output || ""
                        textFormat: Text.PlainText
                        color: jobCard.modelData.status === "failed" ? historyPage.colors.danger : historyPage.colors.secondary
                        wrapMode: Text.WrapAnywhere
                    }
                }
            }

            Label {
                anchors.centerIn: parent
                visible: historyPage.jobs.length === 0
                text: historyPage.workspace.history.length ? qsTr("No jobs match this search.") : qsTr("Finished jobs will appear here.")
                color: historyPage.colors.secondary
            }
        }
    }
}

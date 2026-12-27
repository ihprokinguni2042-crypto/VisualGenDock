import QtQuick
import QtQuick.Controls

Button {
    id: action

    required property QtObject colors
    implicitHeight: 34
    leftPadding: 11
    rightPadding: 11

    background: Rectangle {
        implicitWidth: 70
        radius: 7
        color: action.enabled && (action.hovered || action.down) ? colors.selection : colors.field
        border.color: action.activeFocus ? colors.accent : colors.border
    }

    contentItem: Label {
        text: action.text
        textFormat: Text.PlainText
        color: action.enabled ? colors.text : colors.secondary
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
}

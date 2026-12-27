import QtQuick
import QtQuick.Controls

ComboBox {
    id: select

    required property QtObject colors
    implicitHeight: 36
    leftPadding: 10
    rightPadding: 32

    background: Rectangle {
        implicitWidth: 110
        radius: 7
        color: select.down ? colors.selection : colors.field
        border.color: select.activeFocus ? colors.accent : colors.border
    }

    contentItem: Label {
        text: select.displayText
        textFormat: Text.PlainText
        color: select.enabled ? colors.text : colors.secondary
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }

    indicator: Label {
        x: select.width - width - 7
        width: 22
        height: select.height
        text: "▾"
        color: select.enabled ? colors.accent : colors.secondary
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}

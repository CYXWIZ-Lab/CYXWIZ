#include "gui/settings_edit.h"

#include <google/protobuf/util/message_differencer.h>

#include <vector>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;

bool Same(const pb::GetConfigResponse& a, const pb::GetConfigResponse& b) {
    return google::protobuf::util::MessageDifferencer::Equals(a, b);
}

pb::GetConfigResponse WithChanges(pb::GetConfigResponse now, const pb::GetConfigResponse& were, const pb::GetConfigResponse& edited) {
    const auto* const all = now.GetDescriptor();
    for (int i = 0; i < all->field_count(); ++i) {
        const std::vector<const google::protobuf::FieldDescriptor*> field{all->field(i)};
        auto one = were, rest = edited;
        now.GetReflection()->SwapFields(&one, &rest, field);  // as they were, with this one as it is on the page
        if (!Same(one, were)) now.GetReflection()->SwapFields(&now, &one, field);
    }
    return now;
}

}  // namespace cyxwiz::servernode::gui

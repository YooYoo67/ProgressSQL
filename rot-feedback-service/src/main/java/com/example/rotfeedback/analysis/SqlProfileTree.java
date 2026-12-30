package com.example.rotfeedback.analysis;

import java.util.Collections;
import java.util.List;

/**
 * Tree of SQL structural profiles (main query + CTEs + subqueries + set-op branches).
 */
public record SqlProfileTree(
        String nodeType,
        SqlStructureProfile localProfile,
        List<SqlProfileTree> children,
        String cteName,
        String setOpType) {

    public SqlProfileTree {
        nodeType = nodeType == null ? "UNKNOWN" : nodeType;
        localProfile = localProfile == null ? SqlStructureProfile.empty() : localProfile;
        children = children == null ? List.of() : Collections.unmodifiableList(children);
    }

    public static SqlProfileTree emptyRoot() {
        return new SqlProfileTree("ROOT", SqlStructureProfile.empty(), List.of(), null, null);
    }
}

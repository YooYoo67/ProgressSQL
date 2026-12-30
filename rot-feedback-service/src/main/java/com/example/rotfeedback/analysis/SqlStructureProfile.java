package com.example.rotfeedback.analysis;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/** Lightweight structural fingerprint (MVP stand-in for a full ROT). */
public record SqlStructureProfile(
        int joinCount,
        int selectItemCount,
        boolean hasWhere,
        boolean hasGroupBy,
        boolean hasHaving,
        boolean hasOrderBy,
        boolean hasLimit,
        boolean hasAggregate,
        boolean distinct,
        Set<String> tables,
        Set<String> selectSignatures,
        Set<String> wherePredicates,
        Set<String> whereColumns,
        Set<String> joinSignatures,
        Set<String> joinTypes,
        Set<String> groupByColumns,
        Set<String> havingPredicates,
        Set<String> orderBySignatures) {

    public static SqlStructureProfile empty() {
        return new SqlStructureProfile(
                0,
                0,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                Set.of(),
                Set.of(),
                Set.of(),
                Set.of(),
                Set.of(),
                Set.of(),
                Set.of(),
                Set.of(),
                Set.of());
    }

    public SqlStructureProfile {
        tables = immutable(tables);
        selectSignatures = immutable(selectSignatures);
        wherePredicates = immutable(wherePredicates);
        whereColumns = immutable(whereColumns);
        joinSignatures = immutable(joinSignatures);
        joinTypes = immutable(joinTypes);
        groupByColumns = immutable(groupByColumns);
        havingPredicates = immutable(havingPredicates);
        orderBySignatures = immutable(orderBySignatures);
    }

    private static Set<String> immutable(Set<String> in) {
        if (in == null || in.isEmpty()) {
            return Set.of();
        }
        return Collections.unmodifiableSet(new LinkedHashSet<>(in));
    }
}

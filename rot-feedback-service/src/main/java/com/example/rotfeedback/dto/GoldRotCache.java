package com.example.rotfeedback.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.fasterxml.jackson.databind.annotation.JsonNaming;

/**
 * Optional JSON inside {@code gold_rot} string from dataset (Python {@code gt_rot_cache}).
 */
@JsonIgnoreProperties(ignoreUnknown = true)
@JsonNaming(PropertyNamingStrategies.SnakeCaseStrategy.class)
public class GoldRotCache {

    private Integer joinCount;
    private Integer selectCount;
    private Boolean hasWhere;
    private Boolean hasGroupBy;
    private Boolean hasAggregate;
    private Integer tableCount;

    public Integer getJoinCount() {
        return joinCount;
    }

    public void setJoinCount(Integer joinCount) {
        this.joinCount = joinCount;
    }

    public Integer getSelectCount() {
        return selectCount;
    }

    public void setSelectCount(Integer selectCount) {
        this.selectCount = selectCount;
    }

    public Boolean getHasWhere() {
        return hasWhere;
    }

    public void setHasWhere(Boolean hasWhere) {
        this.hasWhere = hasWhere;
    }

    public Boolean getHasGroupBy() {
        return hasGroupBy;
    }

    public void setHasGroupBy(Boolean hasGroupBy) {
        this.hasGroupBy = hasGroupBy;
    }

    public Boolean getHasAggregate() {
        return hasAggregate;
    }

    public void setHasAggregate(Boolean hasAggregate) {
        this.hasAggregate = hasAggregate;
    }

    public Integer getTableCount() {
        return tableCount;
    }

    public void setTableCount(Integer tableCount) {
        this.tableCount = tableCount;
    }
}
